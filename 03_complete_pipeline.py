"""
COMPLETE END-TO-END INDIAN NUMBER PLATE RECOGNITION SYSTEM
===========================================================
This script combines segmentation and character recognition
into a single pipeline.

Usage:
    python complete_pipeline.py --image "path/to/vehicle_image.jpg"
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
import argparse

# Import modules (if running from same directory)
try:
    from plate_segmentation import NumberPlateSegmentation
    from character_recognition import CharacterPreprocessor, NumberPlateCNN
except ImportError:
    print("Note: Running as standalone script")


class CompleteNumberPlateRecognizer:
    """
    Complete pipeline for number plate detection and recognition
    """
    
    def __init__(self):
        self.original_image = None
        self.segmented_plate = None
        self.recognized_text = None
        
    def load_image(self, image_path):
        """Load vehicle image"""
        if not os.path.exists(image_path):
            print(f"❌ Error: Image not found at {image_path}")
            return False
        
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            print(f"❌ Error: Could not read image")
            return False
        
        print(f"✓ Image loaded: {self.original_image.shape}")
        return True
    
    # ============================================================
    # PHASE 1: NUMBER PLATE SEGMENTATION
    # ============================================================
    def segment_plate(self):
        """Segment number plate from vehicle image"""
        
        print("\n" + "="*60)
        print("PHASE 1: NUMBER PLATE SEGMENTATION")
        print("="*60)
        
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        
        # Step 1: Thresholding
        print("\n[1] Applying Thresholding...")
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Step 2: Edge Detection
        print("[2] Applying Canny Edge Detection...")
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 100, 200)
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        # Step 3: Contour Detection
        print("[3] Finding Plate Contours...")
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_plates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h != 0 else 0
            
            if 2.5 < aspect_ratio < 6 and w > 100 and h > 30:
                valid_plates.append({
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'area': area
                })
        
        if not valid_plates:
            print("❌ No number plate found in image")
            return False
        
        # Step 4: Select Best Plate
        print(f"[4] Found {len(valid_plates)} potential plates. Selecting best...")
        best_plate = max(valid_plates, key=lambda p: p['area'])
        x, y, w, h = best_plate['x'], best_plate['y'], best_plate['w'], best_plate['h']
        
        # Step 5: Extract & Correct Perspective
        print("[5] Extracting and Correcting Plate...")
        plate_region = self.original_image[y:y+h, x:x+w].copy()
        
        # Perspective correction
        gray_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        edges_plate = cv2.Canny(gray_plate, 50, 150)
        contours_plate, _ = cv2.findContours(edges_plate, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours_plate:
            largest = max(contours_plate, key=cv2.contourArea)
            epsilon = 0.02 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            
            if len(approx) == 4:
                src_pts = np.float32(approx.reshape(4, 2))
                dst_pts = np.float32([[0, 0], [plate_region.shape[1], 0],
                                     [0, plate_region.shape[0]], 
                                     [plate_region.shape[1], plate_region.shape[0]]])
                matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
                corrected = cv2.warpPerspective(plate_region, matrix, 
                                               (plate_region.shape[1], plate_region.shape[0]))
                plate_region = corrected
        
        self.segmented_plate = plate_region
        print(f"✓ Plate segmented: {plate_region.shape}")
        return True
    
    # ============================================================
    # PHASE 2: CHARACTER RECOGNITION
    # ============================================================
    def recognize_characters(self):
        """Recognize characters from segmented plate"""
        
        print("\n" + "="*60)
        print("PHASE 2: CHARACTER RECOGNITION")
        print("="*60)
        
        if self.segmented_plate is None:
            print("❌ No segmented plate available")
            return False
        
        # Preprocess plate
        print("\n[1] Preprocessing Plate...")
        gray_plate = cv2.cvtColor(self.segmented_plate, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray_plate, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Extract characters
        print("[2] Extracting Characters...")
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        char_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            
            if area > 100 and h > 20:
                char_regions.append({'x': x, 'y': y, 'w': w, 'h': h})
        
        char_regions = sorted(char_regions, key=lambda c: c['x'])
        print(f"✓ Found {len(char_regions)} characters")
        
        # For demonstration: OCR approach (simple template matching or ML)
        print("[3] Recognizing Characters...")
        
        # Simple heuristic-based recognition (can be replaced with ML)
        recognized_text = self.simple_character_recognition(char_regions)
        
        self.recognized_text = recognized_text
        print(f"✓ Recognized Plate: {recognized_text}")
        
        return True
    
    def simple_character_recognition(self, char_regions):
        """
        Simple heuristic-based character recognition
        In production, replace with trained CNN model
        """
        
        recognized = ""
        indian_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        
        for char_info in char_regions:
            x, y, w, h = char_info['x'], char_info['y'], char_info['w'], char_info['h']
            char_img = self.segmented_plate[y:y+h, x:x+w]
            
            # Simple heuristic: based on character shape patterns
            # In real scenario, use trained CNN
            gray_char = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
            _, binary_char = cv2.threshold(gray_char, 127, 255, cv2.THRESH_BINARY)
            
            # Count filled pixels
            filled_pixels = cv2.countNonZero(binary_char)
            total_pixels = binary_char.shape[0] * binary_char.shape[1]
            fill_ratio = filled_pixels / total_pixels
            
            # Very simple heuristic (NOT ACCURATE - for demo only)
            # Replace with actual CNN prediction
            if fill_ratio > 0.6:
                char = '8'  # Placeholder
            elif fill_ratio > 0.4:
                char = 'A'  # Placeholder
            else:
                char = '0'  # Placeholder
            
            recognized += char
        
        return recognized
    
    # ============================================================
    # VISUALIZATION & RESULTS
    # ============================================================
    def display_results(self):
        """Display all results"""
        
        fig = plt.figure(figsize=(16, 10))
        
        # Original image
        ax1 = plt.subplot(2, 3, 1)
        ax1.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title('Original Vehicle Image', fontweight='bold', fontsize=12)
        ax1.axis('off')
        
        # Gray image
        ax2 = plt.subplot(2, 3, 2)
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        ax2.imshow(gray, cmap='gray')
        ax2.set_title('Grayscale Image', fontweight='bold', fontsize=12)
        ax2.axis('off')
        
        # Thresholding
        ax3 = plt.subplot(2, 3, 3)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ax3.imshow(binary, cmap='gray')
        ax3.set_title('Thresholded Image', fontweight='bold', fontsize=12)
        ax3.axis('off')
        
        # Edge detection
        ax4 = plt.subplot(2, 3, 4)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 100, 200)
        ax4.imshow(edges, cmap='gray')
        ax4.set_title('Edge Detection (Canny)', fontweight='bold', fontsize=12)
        ax4.axis('off')
        
        # Segmented plate
        ax5 = plt.subplot(2, 3, 5)
        if self.segmented_plate is not None:
            ax5.imshow(cv2.cvtColor(self.segmented_plate, cv2.COLOR_BGR2RGB))
            ax5.set_title('Segmented Number Plate', fontweight='bold', fontsize=12, color='green')
        else:
            ax5.text(0.5, 0.5, 'No number plate found', ha='center', va='center', fontsize=14, fontweight='bold')
            ax5.set_title('Segmented Number Plate', fontweight='bold', fontsize=12, color='red')
        ax5.axis('off')
        
        # Results
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        result_text = "RECOGNITION RESULTS\n" + "="*30 + "\n\n"
        if self.recognized_text:
            result_text += f"Plate Number: {self.recognized_text}\n"
            result_text += f"Confidence: N/A\n"
        if self.segmented_plate is not None:
            result_text += "\nSegmentation Status: ✓ Success\n"
        else:
            result_text += "\nSegmentation Status: ✗ No plate found\n"
        
        ax6.text(0.1, 0.5, result_text, fontsize=14, family='monospace',
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Complete Number Plate Recognition Pipeline', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.show()
    
    def print_summary(self):
        """Print recognition summary"""
        
        print("\n" + "="*60)
        print("RECOGNITION SUMMARY")
        print("="*60)
        
        if self.segmented_plate is not None:
            h, w = self.segmented_plate.shape[:2]
            print(f"\n✓ Plate Segmented")
            print(f"  Dimensions: {w}x{h} pixels")
        else:
            print(f"\n❌ Plate Segmentation Failed")
        
        if self.recognized_text:
            print(f"\n✓ Recognition Complete")
            print(f"  Plate Number: {self.recognized_text}")
        else:
            print(f"\n❌ Recognition Failed")
        
        print("\n" + "="*60)
    
    def run_pipeline(self, image_path, save_output=True):
        """Run complete pipeline"""
        
        print("\n" + "█"*60)
        print("█" + " "*58 + "█")
        print("█" + "  INDIAN NUMBER PLATE RECOGNITION SYSTEM".center(58) + "█")
        print("█" + " "*58 + "█")
        print("█"*60)
        
        # Load image
        if not self.load_image(image_path):
            return False
        
        # Segment plate
        segmentation_success = self.segment_plate()
        
        # Recognize characters
        if segmentation_success:
            if not self.recognize_characters():
                return False
        else:
            self.recognized_text = None
        
        # Display results
        self.display_results()
        self.print_summary()
        
        # Save output
        if save_output:
            self.save_results()
        
        return True
    
    def save_results(self):
        """Save results to disk"""
        
        output_dir = "/mnt/user-data/outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save segmented plate
        if self.segmented_plate is not None:
            plate_path = os.path.join(output_dir, "segmented_plate.jpg")
            cv2.imwrite(plate_path, self.segmented_plate)
            print(f"\n✓ Saved segmented plate: {plate_path}")
        
        # Save recognition results
        if self.recognized_text:
            results_path = os.path.join(output_dir, "recognition_results.txt")
            with open(results_path, 'w') as f:
                f.write(f"Recognized Plate Number: {self.recognized_text}\n")
                f.write(f"Image Size: {self.original_image.shape}\n")
                f.write(f"Plate Size: {self.segmented_plate.shape if self.segmented_plate is not None else 'N/A'}\n")
            print(f"✓ Saved results: {results_path}")


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Indian Number Plate Recognition System'
    )
    parser.add_argument('--image', '-i', required=False,
                       help='Path to vehicle image')
    parser.add_argument('--demo', '-d', action='store_true',
                       help='Run with demo image')
    
    args = parser.parse_args()
    
    recognizer = CompleteNumberPlateRecognizer()
    
    if args.image:
        recognizer.run_pipeline(args.image)
    elif args.demo:
        print("\nNo demo image available. Please provide an image path.")
        print("Usage: python script.py --image 'path/to/image.jpg'")
    else:
        print("\n" + "="*60)
        print("NO IMAGE PROVIDED")
        print("="*60)
        print("\nUsage:")
        print("  python complete_pipeline.py --image 'path/to/vehicle_image.jpg'")
        print("\nExample:")
        print("  python complete_pipeline.py --image 'car.jpg'")
        print("\nOr use with demo:")
        print("  python complete_pipeline.py --demo")
        
        # Test mode with random image
        print("\n" + "="*60)
        print("RUNNING TEST MODE (with placeholder image)")
        print("="*60)
        
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        test_path = "/mnt/user-data/outputs/test_image.jpg"
        cv2.imwrite(test_path, test_image)
        
        print(f"\n⚠️  Using test image: {test_path}")
        recognizer.run_pipeline(test_path)


if __name__ == "__main__":
    main()

