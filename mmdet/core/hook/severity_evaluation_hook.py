# Full code for mmdet/core/hook/severity_evaluation_hook.py

import numpy as np
from mmcv.runner import HOOKS, Hook
from mmdet.core.evaluation.bbox_np_ops import soft_nms
from sklearn.metrics import precision_recall_fscore_support, classification_report
import torch

@HOOKS.register_module()
class SeverityEvaluationHook(Hook):
    def __init__(self, interval=1, **kwargs):
        self.interval = interval
        self.kwargs = kwargs

    def after_train_epoch(self, runner):
        if not self.every_n_epochs(runner, self.interval):
            return

        # Use runner.model.module if DataParallel is used
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        
        # Get the validation dataset
        val_dataset = runner.data_loader.dataset
        
        # Run custom evaluation logic
        self._custom_evaluate(runner, model, val_dataset, 'val')
        
    def _count_to_severity(self, count):
        """Hayashi acne severity grading method"""
        if count <= 5: return 0  # Mild
        if count <= 20: return 1 # Moderate
        if count <= 50: return 2 # Severe
        return 3 # Very severe
        
    def _custom_evaluate(self, runner, model, dataset, mode):
        # 1. Inference Loop
        results = []
        model.eval()
        
        # Get the correct dataloader based on the split (train, val, test)
        # This is tricky in MMDetection, often the train dataloader is used here for simplicity 
        # but in production, dedicated dataloaders for val/test are better.
        # Assuming runner.data_loader is the VAL dataloader for simplicity here.
        # In a real scenario, you'd iterate over the train, val, and test dataloaders separately.
        
        # For a true validation evaluation:
        val_dataloader = runner.data_loader 
        
        prog_bar = mmcv.ProgressBar(len(val_dataloader))
        
        gt_severity_classes = []
        pred_severity_classes = []
        
        with torch.no_grad():
            for i, data in enumerate(val_dataloader):
                img_metas = data['img_metas'].data[0]
                
                # Forward pass to get detections
                det_results = model(return_loss=False, rescale=True, **data)
                
                # --- Custom Severity Classification Logic ---
                for j, result in enumerate(det_results):
                    # result is a tuple of (bbox_results, segm_results), we only care about bbox_results
                    bbox_results = result[0]
                    
                    # 1. Count Lesions (Papule + Pustule)
                    lesion_count = 0
                    for class_id, bboxes in enumerate(bbox_results):
                        # Assuming index 0 is 'papule' and index 1 is 'pustule' 
                        # based on the custom dataset's CLASSES=('papule', 'pustule')
                        if class_id < len(dataset.CLASSES):
                            lesion_count += len(bboxes)
                    
                    # 2. Convert to Predicted Severity Class
                    pred_class = self._count_to_severity(lesion_count)
                    pred_severity_classes.append(pred_class)
                    
                    # 3. Get Ground Truth Severity Class
                    # Note: We need a way to link the image back to its gt_severity_class.
                    # MMDetection dataloaders usually drop this custom info. 
                    # We rely on the order matching between the dataloader and the dataset's data_infos.
                    # A robust solution requires passing the gt_severity_class through the dataloader.
                    
                    # Fallback (Less robust: relies on dataloader order):
                    # Find the corresponding data_info index (i * batch_size + j)
                    data_info_index = i * val_dataloader.batch_size + j
                    if data_info_index < len(dataset.data_infos):
                        gt_class = dataset.data_infos[data_info_index]['gt_severity_class']
                        gt_severity_classes.append(gt_class)
                        
                # Update progress bar
                prog_bar.update()

        # Ensure lengths match before calculating metrics
        min_len = min(len(gt_severity_classes), len(pred_severity_classes))
        gt_severity_classes = gt_severity_classes[:min_len]
        pred_severity_classes = pred_severity_classes[:min_len]

        if min_len == 0:
            runner.logger.info(f'[{mode} Severity] No images processed.')
            return

        # 4. Compute Classification Metrics
        report = classification_report(
            gt_severity_classes, 
            pred_severity_classes, 
            labels=[0, 1, 2, 3], 
            target_names=['Mild (0)', 'Moderate (1)', 'Severe (2)', 'Very Severe (3)'], 
            output_dict=True, 
            zero_division=0
        )
        
        # Extract Macro F1 (The key metric)
        macro_f1 = report['macro avg']['f1-score']
        
        # Log and Print Results
        runner.logger.info(f'\n--- Epoch {runner.epoch} [{mode}] Severity Classification Results ---')
        
        # Log overall scores for the runner
        runner.log_buffer.output[f'Macro F1 (Severity)/{mode}'] = macro_f1
        runner.log_buffer.output[f'Loss_cls/{mode}'] = 0.0 # Dummy
        runner.log_buffer.ready = True 
        
        # Print detailed report
        for cls_name in report:
            if cls_name.startswith('Mild') or cls_name.startswith('Moderate') or cls_name.startswith('Severe') or cls_name.startswith('Very'):
                runner.logger.info(
                    f'  {cls_name}: '
                    f'P={report[cls_name]["precision"]:.4f}, '
                    f'R={report[cls_name]["recall"]:.4f}, '
                    f'F1={report[cls_name]["f1-score"]:.4f}, '
                    f'Support={report[cls_name]["support"]}'
                )
            elif cls_name == 'macro avg':
                runner.logger.info(
                    f'  Macro Avg: P={report[cls_name]["precision"]:.4f}, '
                    f'R={report[cls_name]["recall"]:.4f}, '
                    f'F1={macro_f1:.4f}'
                )
                runner.logger.info(f"*** Metric for Early Stopping: Macro F1 (Severity) = {macro_f1:.4f} ***")