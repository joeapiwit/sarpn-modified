# Full code for configs/acne_severity_rpn.py

_base_ = [
    '../_base_/models/rpn_r50_fpn.py', # Base RPN model definition
    '../_base_/schedules/schedule_1x.py', # Base schedule (we will override LR and epoch)
    '../_base_/default_runtime.py' # Default runtime settings
]

# --- 1. DATASET SETUP ---
# NOTE: The fold and split variables are placeholders, their values will be injected 
# via the train.sh script using --cfg-options.
data_root = '/mnt/wd-ssd-4tb/acne_classifiers/datasets/image_restructured_acnescu/'

# Normalization values
img_norm_cfg = dict(
    mean=[0.45815152, 0.361242, 0.29348266], 
    std=[0.2814769, 0.226306, 0.20132513], 
    to_rgb=True
)

# Training pipeline
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    # Resize(256)
    dict(type='Resize', img_scale=(256, 256), keep_ratio=False),
    # RandomCrop(224)
    dict(type='RandomCrop', crop_size=(224, 224)),
    # RandomHorizontalFlip (50 50)
    dict(type='RandomFlip', flip_ratio=0.5),
    # RandomRotate(20) - MMDetection requires a specific transform for this
    # We use a simple Rotate for demonstration, ensure it's installed/available
    dict(type='Rotate', level=20, max_rotate_degree=20, prob=0.5), 
    # ToTensor -> Normalize
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]

# Validation/Test pipeline (No heavy augmentation, just resize and normalize)
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(256, 256), # Use 256x256 for consistent evaluation
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=False),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

# Data Configuration
data = dict(
    # Batch sizes: train 32, for val and test = 2
    samples_per_gpu=32, 
    workers_per_gpu=4,
    train=dict(
        type='AcneSeverityDataset', # Use custom dataset
        ann_file=data_root + 'all_whole.json', # Bounding box annotation
        img_prefix=data_root,
        pipeline=train_pipeline,
        data_root=data_root, # Pass root for split file loading
        split='train', # Used to find NNEW_train_fold.txt
        fold=0 # This is a placeholder, overridden by train.sh
    ),
    val=dict(
        type='AcneSeverityDataset',
        ann_file=data_root + 'all_whole.json',
        img_prefix=data_root,
        pipeline=test_pipeline,
        data_root=data_root,
        split='val',
        fold=0, # Placeholder
        samples_per_gpu=2 # Batch size for val
    ),
    test=dict(
        type='AcneSeverityDataset',
        ann_file=data_root + 'all_whole.json',
        img_prefix=data_root,
        pipeline=test_pipeline,
        data_root=data_root,
        split='test',
        fold=0, # Placeholder
        samples_per_gpu=2 # Batch size for test
    )
)

# --- 2. MODEL CONFIG ---
# You need to adjust the number of classes for the RPN head.
# AcneSeverityDataset.CLASSES = ('papule', 'pustule') -> 2 classes
model = dict(
    rpn_head=dict(
        num_classes=2 # Only papule and pustule
    ),
    # The SA-RPN change is in mmdet/models/dense_heads/rpn_head_nwd.py 
    # as mentioned in the original README, we assume that file is already correct.
)

# --- 3. SCHEDULE CONFIG (LR and Epochs) ---
# Max epoch = 120
runner = dict(type='EpochBasedRunner', max_epochs=120)

# LR schedule: SGD LR halves at epochs 30, 60, 90
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[30, 60, 90]
)

# Optimizer (SGD is assumed from the base schedule but ensure it's correct)
optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001)

# --- 4. EVALUATION & HOOKS ---
# Disable the default COCO evaluation
evaluation = dict(interval=1, metric=['bbox'], save_best='auto') # Dummy metrics, actual evaluation is done by hook

# Custom hooks for Severity Classification and Early Stopping
custom_hooks = [
    # Custom hook for metric calculation (must be imported/registered)
    dict(
        type='SeverityEvaluationHook', 
        interval=1 # Evaluation cadence: every epoch on train, val, test
    ),
    # Early stopping
    dict(
        type='EarlyStoppingHook', 
        monitor='Macro F1 (Severity)/val', # Key reported by custom hook
        rule='greater',
        patience=20
    )
]

# Set the save_best metric to the custom F1 score
checkpoint_config = dict(
    interval=1, 
    max_keep_ckpts=1,
    save_best='Macro F1 (Severity)/val',
    rule='greater'
)