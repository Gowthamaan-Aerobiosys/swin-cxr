"""
SwinCXR - Training and Evaluation Script
======================================

This script serves as the main entry point for training and evaluating
the SwinCXR model. It handles command-line arguments, sets hyperparameters,
and orchestrates the model training and evaluation process.

Author: Your Name
Company: Your Company Name
Version: 1.0.0
Last Updated: September 14, 2025
"""

import os
import cxr_dataset as CXR
import eval_model as E
import model as M
import argparse
import torch

os.chdir("./")

# Parse command line arguments
parser = argparse.ArgumentParser(description='SwinCXR - Train or evaluate chest X-ray classification model')
parser.add_argument('--images_path', default='/images/', help='Path to directory containing chest X-ray images')
parser.add_argument('--mode', default='train', choices=['train', 'eval'], help='Mode: train model or evaluate on test set')
args = parser.parse_args()

# Set configuration parameters
mode = args.mode
PATH_TO_IMAGES = args.images_path
WEIGHT_DECAY = 1e-4           # L2 regularization strength
LEARNING_RATE = 0.0001        # Initial learning rate for optimizer
EPOCHS = 50                   # Number of training epochs
BATCH_SIZE = 32               # Batch size for training and evaluation

print("=" * 60)
print("SwinCXR - Chest X-ray Classification System")
print("=" * 60)
print(f"Mode: {mode.upper()}")
print(f"Images path: {PATH_TO_IMAGES}")

if mode == "train":
    print(f"Starting training for {EPOCHS} epochs...")
    print(f"Batch size: {BATCH_SIZE}, Learning rate: {LEARNING_RATE}, Weight decay: {WEIGHT_DECAY}")
    # Train the SwinCXR model
    model, best_epoch = M.train_transformer(PATH_TO_IMAGES, LEARNING_RATE, WEIGHT_DECAY, EPOCHS, BATCH_SIZE)
    print(f"Training completed. Best epoch: {best_epoch}")
elif mode == "eval":
    print("Loading model checkpoint for evaluation...")
    # Load model weights for evaluation
    checkpoint_best = torch.load('results/checkpoint')
    model = checkpoint_best['model']
    print("Model loaded successfully")
    
# Generate predictions and calculate AUC scores
print("Running evaluation on test dataset...")
preds, aucs = E.make_pred_multilabel(model, PATH_TO_IMAGES)
print("Evaluation complete. Results saved to results/preds.csv and results/aucs.csv")