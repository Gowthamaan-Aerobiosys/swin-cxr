"""
SwinCXR - Chest X-ray Classification Inference Module
====================================================

This module provides a standalone inference capability for the SwinCXR model,
enabling rapid classification of chest X-ray images for 14 different pathologies.

The model is based on a modified Swin Transformer architecture and has been
optimized for clinical deployment.

Author: Your Name
Company: Your Company Name
Version: 1.0.0
Last Updated: September 14, 2025
"""

import torch
from torch.autograd import Variable
import pandas as pd
import numpy as np
from torchvision import transforms
from PIL import Image
import model as M
import os
import argparse
import time

def run_inference_on_image(image_path):
    """
    Run inference on a single chest X-ray image using the trained SwinCXR model.
    
    This function handles the complete inference pipeline including:
    1. Image loading and preprocessing
    2. Model loading
    3. Inference execution
    4. Postprocessing of results
    
    Args:
        image_path (str): Absolute or relative path to the chest X-ray image file
                         Supported formats: JPEG, PNG, DICOM (with PIL DICOM plugin)
    
    Returns:
        dict: Dictionary with disease labels as keys and probability scores as values,
              indicating likelihood of each pathology
    
    Raises:
        FileNotFoundError: If the image file does not exist
        RuntimeError: If the model checkpoint cannot be loaded
        ValueError: If the image format is not supported
    """
    # Validate input file existence
    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} does not exist")
        return None
        
    # Verify model checkpoint availability
    checkpoint_path = 'results/checkpoint'
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        print("Please ensure the pre-trained model has been properly downloaded and placed in the results directory")
        return None
    
    # Load and initialize model from checkpoint
    print("Loading SwinCXR model from checkpoint...")
    start_time = time.time()
    try:
        # Handle different device availability (GPU/CPU)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model = checkpoint['model']
        model.eval()  # Set model to evaluation mode for inference
        print(f"Model loaded successfully in {time.time() - start_time:.2f} seconds")
    except Exception as e:
        print(f"Failed to load model: {str(e)}")
        return None
    
    # Define image preprocessing pipeline
    # These normalization values are derived from ImageNet and work well for transfer learning
    mean = [0.485, 0.456, 0.406]  # RGB channel means
    std = [0.229, 0.224, 0.225]   # RGB channel standard deviations
    transform = transforms.Compose([
        transforms.Resize(224),       # Resize to match model input requirements
        transforms.CenterCrop(224),   # Center crop to ensure consistent aspect ratio
        transforms.ToTensor(),        # Convert to tensor and scale to [0,1]
        transforms.Normalize(mean, std)  # Normalize with ImageNet statistics
    ])
    
    # Load and preprocess the image
    print(f"Processing image: {image_path}")
    try:
        # Open image and convert to RGB (handles grayscale images properly)
        image = Image.open(image_path).convert('RGB')
        # Apply preprocessing transforms and add batch dimension
        image_tensor = transform(image).unsqueeze(0)  
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        print("Please ensure the image is a valid format (JPEG, PNG, etc.)")
        return None
    
    # Move model and input to appropriate device (GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    image_tensor = image_tensor.to(device)
    
    # Define the pathology classes according to the NIH ChestX-ray14 dataset
    # These labels correspond to the model's output nodes
    LABELS = [
        'Atelectasis',       # Collapse or closure of lung tissue
        'Cardiomegaly',      # Enlarged heart
        'Effusion',          # Fluid accumulation around lungs
        'Infiltration',      # Substance filling air spaces
        'Mass',              # Abnormal tissue mass
        'Nodule',            # Small rounded opacity in lung
        'Pneumonia',         # Lung inflammation from infection
        'Pneumothorax',      # Air in pleural space causing lung collapse
        'Consolidation',     # Lung tissue filled with liquid
        'Edema',             # Fluid in lung air sacs
        'Emphysema',         # Damaged alveoli causing air trapping
        'Fibrosis',          # Scarring of lung tissue
        'Pleural_Thickening', # Thickening of the pleural space
        'Hernia'             # Protrusion of organs through diaphragm
    ]
    
    # Execute model inference
    print("Running inference with SwinCXR model...")
    inference_start = time.time()
    try:
        with torch.no_grad():  # Disable gradient calculation for inference
            # Forward pass through the model
            outputs = model(image_tensor)
            # Apply sigmoid activation to convert logits to probability scores
            probs = torch.sigmoid(outputs).cpu().numpy()[0]
        print(f"Inference completed in {time.time() - inference_start:.3f} seconds")
    except RuntimeError as e:
        print(f"Inference failed: {str(e)}")
        if 'CUDA out of memory' in str(e):
            print("GPU memory insufficient. Try using CPU by disabling CUDA")
        return None
    
    # Create structured predictions dictionary for easy access
    predictions = {label: float(prob) for label, prob in zip(LABELS, probs)}
    
    # Display results to user, sorted by probability (highest first)
    print("\nPrediction Results:")
    print("-" * 40)
    for label, prob in sorted(predictions.items(), key=lambda x: x[1], reverse=True):
        # Format as both decimal and percentage for clarity
        print(f"{label}: {prob:.4f} ({prob*100:.1f}%)")
    
    return predictions

if __name__ == "__main__":
    """
    Command-line interface for running SwinCXR model inference on chest X-ray images.
    
    Usage:
        python run_inference.py --image_path path/to/image.jpg
    
    Example:
        python run_inference.py --image_path test.jpg
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='SwinCXR - Run chest X-ray pathology detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--image_path', 
        type=str, 
        default="test.jpg", 
        help='Path to the chest X-ray image file for analysis'
    )
    
    # Process arguments and run inference
    args = parser.parse_args()
    image_path = args.image_path
    
    print("=" * 60)
    print("SwinCXR - Chest X-ray Pathology Detection")
    print("=" * 60)
    print(f"Running inference on image: {image_path}")
    
    # Execute inference and time the entire process
    total_start_time = time.time()
    predictions = run_inference_on_image(image_path)
    total_time = time.time() - total_start_time
    
    if predictions:
        print(f"\nTotal processing time: {total_time:.2f} seconds")
        print("\nAnalysis complete. For integration with clinical systems, see README.md")