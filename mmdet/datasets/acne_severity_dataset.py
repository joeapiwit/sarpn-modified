# Full code for mmdet/datasets/acne_severity_dataset.py

import os
import mmcv
import numpy as np
from mmdet.datasets import CocoDataset
from mmdet.datasets.builder import DATASETS

@DATASETS.register_module()
class AcneSeverityDataset(CocoDataset):
    """
    Custom Dataset for Acne Severity Classification using SA-RPN detections.
    Inherits from CocoDataset for easy bounding box annotation loading.
    """
    CLASSES = ('papule', 'pustule') # Focus on the two lesion types for counting

    def __init__(self, **kwargs):
        self.fold = kwargs.pop('fold', None)
        self.split = kwargs.pop('split', 'train') # 'train', 'val', or 'test'
        super().__init__(**kwargs)
        
        # Load custom severity labels and splits
        self.severity_labels = self._load_custom_splits()

    def _load_custom_splits(self):
        """
        Loads the NNEW_...txt file to get the list of image files 
        and their ground truth severity class (0-3).
        """
        if self.fold is None:
            raise ValueError("Fold number is required for AcneSeverityDataset.")
            
        split_file = os.path.join(self.data_root, f'NNEW_{self.split}_{self.fold}.txt')
        
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Custom split file not found: {split_file}")
            
        print(f"Loading custom split from: {split_file}")
        
        severity_labels = {}
        with open(split_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    img_name, severity_class, lesion_count = parts
                    # Store image name (e.g., '186.jpg') -> (severity_class, lesion_count)
                    severity_labels[img_name] = (int(severity_class), int(lesion_count))

        # Filter the COCO dataset's image list based on the custom split
        # The COCO annotations are loaded in self.data_infos (from super().__init__)
        
        # 1. Map image filename to data_info index
        filename_to_index = {info['file_name']: i for i, info in enumerate(self.data_infos)}
        
        # 2. Filter data_infos
        filtered_data_infos = []
        for img_name in severity_labels.keys():
            # Images are located in a folder named after the fold
            full_img_name = os.path.join(str(self.fold), img_name)
            
            # Since the original COCO annotations don't use the 'fold/filename' structure, 
            # we need to ensure matching. We'll use the short filename for matching.
            if img_name in filename_to_index:
                info_index = filename_to_index[img_name]
                info = self.data_infos[info_index].copy()
                
                # Update file_name to point to the correct path
                info['file_name'] = full_img_name
                
                # Add ground truth severity info
                info['gt_severity_class'] = severity_labels[img_name][0]
                info['gt_lesion_count'] = severity_labels[img_name][1]
                
                filtered_data_infos.append(info)

        print(f"Loaded {len(filtered_data_infos)} images for {self.split} set (Fold {self.fold}).")
        
        # Replace the original self.data_infos with the filtered list
        self.data_infos = filtered_data_infos
        return severity_labels
    
    # Required for MMDetection v2.x to handle custom class mapping
    def get_ann_info(self, idx):
        return self.data_infos[idx]['ann']

    def evaluate(self, results, logger=None, **kwargs):
        """
        This function will be largely ignored as the main evaluation is done by a custom hook.
        We return a dummy result to keep MMDetection happy.
        """
        return {'mAP_bbox': 0.0, 'Macro F1 (Severity)': 0.0}