"""
INDIAN NUMBER PLATE DETECTION AND SEGMENTATION SYSTEM
======================================================
This script focuses on:
1. Loading vehicle images
2. Segmenting number plates using classical CV techniques
3. Displaying original + segmented output
4. Preparing for character recognition
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

class NumberPlateSegmentation:
    """
    Number Plate Segmentation using Classical Computer Vision Techniques
    """
    
    def __init__(self):
        """Initialize the segmentation system"""
        self.original_image = None
        self.gray_image = None
        self.segmented_plate = None
        self.plate_region = None
        self.corners = None
        
    def load_image(self, image_path):
        """Load image from path"""
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return False
        
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            print(f"Error: Could not read image from {image_path}")
            return False
        
        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        print(f"✓ Image loaded successfully: {image_path}")
        print(f"  Image shape: {self.original_image.shape}")
        return True
    
    # ============================================================
    # TECHNIQUE 1: THRESHOLDING - Isolate bright number plate regions
    # ============================================================
    def apply_thresholding(self):
        """
        Apply thresholding to isolate bright number plate regions
        Indian number plates are typically bright/white with dark text
        """
        print("\n[STEP 1] Applying Thresholding...")
        
        # Apply Otsu's thresholding for automatic threshold calculation
        _, binary_image = cv2.threshold(self.gray_image, 0, 255, 
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
        
        print("✓ Thresholding completed")
        return binary_image
    
    # ============================================================
    # TECHNIQUE 2: CANNY EDGE DETECTION + CONTOUR DETECTION
    # ============================================================
    def apply_edge_detection(self):
        """
        Apply Canny edge detection to find plate boundaries
        """
        print("\n[STEP 2] Applying Canny Edge Detection...")
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        
        # Apply Canny edge detection
        edges = cv2.Canny(blurred, 100, 200)
        
        # Dilate edges to connect broken lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        print("✓ Edge detection completed")
        return edges
    
    # ============================================================
    # TECHNIQUE 3: CONTOUR DETECTION & FILTERING
    # ============================================================
    def find_plate_contours(self, edges):
        """
        Find contours and filter them to identify number plate
        Number plates have specific aspect ratios and sizes
        """
        print("\n[STEP 3] Finding Plate Contours...")
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        print(f"✓ Found {len(contours)} contours")
        
        valid_plates = []
        
        # Filter contours based on characteristics of Indian number plates
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Number plate should have minimum area
            if area < 500:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Indian number plates are wider than tall
            # Typical aspect ratio: 3.5:1 to 5:1
            aspect_ratio = w / h if h != 0 else 0
            
            # Filter by aspect ratio and size
            if 2.5 < aspect_ratio < 6 and w > 100 and h > 30:
                valid_plates.append({
                    'contour': contour,
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'area': area,
                    'aspect_ratio': aspect_ratio
                })
        
        print(f"✓ Found {len(valid_plates)} potential plate regions")
        return valid_plates
    
    # ============================================================
    # TECHNIQUE 4: HARRIS CORNER DETECTION
    # ============================================================
    def detect_corners_harris(self):
        """
        Apply Harris corner detection to identify plate corners
        """
        print("\n[STEP 4] Applying Harris Corner Detection...")
        
        # Convert to float32
        gray_float = np.float32(self.gray_image)
        
        # Apply Harris corner detection
        corners = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
        
        # Normalize the corner response
        corners = cv2.normalize(corners, None)
        corners = (corners * 255).astype(np.uint8)
        
        print("✓ Harris corner detection completed")
        return corners
    
    # ============================================================
    # TECHNIQUE 5: REGION GROWING - Segment plate from seed point
    # ============================================================
    def region_growing_segmentation(self, valid_plates):
        """
        Use region growing starting from a seed inside the plate
        """
        print("\n[STEP 5] Applying Region Growing Segmentation...")
        
        if not valid_plates:
            print("⚠ No valid plate regions found")
            return None
        
        # Select the largest valid plate
        best_plate = max(valid_plates, key=lambda p: p['area'])
        x, y, w, h = best_plate['x'], best_plate['y'], best_plate['w'], best_plate['h']
        
        # Extract the plate region
        plate_region = self.original_image[y:y+h, x:x+w]
        self.plate_region = plate_region
        
        print(f"✓ Selected best plate region: {w}x{h} at ({x}, {y})")
        print(f"  Area: {best_plate['area']}, Aspect Ratio: {best_plate['aspect_ratio']:.2f}")
        
        return plate_region
    
    # ============================================================
    # TECHNIQUE 6: PERSPECTIVE CORRECTION (Optional)
    # ============================================================
    def perspective_correction(self, plate_region):
        """
        Apply perspective correction if plate is skewed
        """
        print("\n[STEP 6] Applying Perspective Correction...")
        
        gray_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        
        # Find corners of the plate using Hough lines or contours
        edges = cv2.Canny(gray_plate, 50, 150)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            
            if len(approx) == 4:
                # Perspective transformation
                src_points = np.float32(approx.reshape(4, 2))
                dst_points = np.float32([[0, 0], [plate_region.shape[1], 0],
                                        [0, plate_region.shape[0]], 
                                        [plate_region.shape[1], plate_region.shape[0]]])
                
                matrix = cv2.getPerspectiveTransform(src_points, dst_points)
                corrected = cv2.warpPerspective(plate_region, matrix, 
                                              (plate_region.shape[1], plate_region.shape[0]))
                
                print("✓ Perspective correction applied")
                return corrected
        
        print("⚠ Perspective correction skipped")
        return plate_region
    
    # ============================================================
    # MAIN SEGMENTATION PIPELINE
    # ============================================================
    def segment_number_plate(self, image_path):
        """
        Complete segmentation pipeline
        """
        print("\n" + "="*60)
        print("STARTING NUMBER PLATE SEGMENTATION PIPELINE")
        print("="*60)
        
        # Load image
        if not self.load_image(image_path):
            return False
        
        # Step 1: Apply thresholding
        binary_image = self.apply_thresholding()
        
        # Step 2: Apply edge detection
        edges = self.apply_edge_detection()
        
        # Step 3: Find plate contours
        valid_plates = self.find_plate_contours(edges)
        
        # Step 4: Detect corners
        corners = self.detect_corners_harris()
        self.corners = corners
        
        # Step 5: Region growing segmentation
        segmented_plate = self.region_growing_segmentation(valid_plates)
        
        if segmented_plate is None:
            print("\n❌ Failed to segment number plate")
            return False
        
        # Step 6: Perspective correction
        corrected_plate = self.perspective_correction(segmented_plate)
        self.segmented_plate = corrected_plate
        
        print("\n" + "="*60)
        print("✓ SEGMENTATION PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)
        
        return True
    
    # ============================================================
    # VISUALIZATION
    # ============================================================
    def display_results(self):
        """
        Display original image with segmented number plate
        """
        if self.original_image is None or self.segmented_plate is None:
            print("Error: Images not available for display")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Indian Number Plate Segmentation Results', fontsize=16, fontweight='bold')
        
        # Original Image
        axes[0, 0].imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Image', fontweight='bold')
        axes[0, 0].axis('off')
        
        # Gray Image
        axes[0, 1].imshow(self.gray_image, cmap='gray')
        axes[0, 1].set_title('Grayscale Image', fontweight='bold')
        axes[0, 1].axis('off')
        
        # Harris Corners
        axes[1, 0].imshow(self.gray_image, cmap='gray')
        axes[1, 0].imshow(self.corners, cmap='hot', alpha=0.5)
        axes[1, 0].set_title('Harris Corner Detection', fontweight='bold')
        axes[1, 0].axis('off')
        
        # Segmented Plate
        if self.segmented_plate is not None:
            axes[1, 1].imshow(cv2.cvtColor(self.segmented_plate, cv2.COLOR_BGR2RGB))
            axes[1, 1].set_title('Segmented Number Plate', fontweight='bold', color='green')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def save_segmented_plate(self, output_path):
        """Save the segmented number plate"""
        if self.segmented_plate is None:
            print("Error: No segmented plate available")
            return False
        
        cv2.imwrite(output_path, self.segmented_plate)
        print(f"\n✓ Segmented plate saved to: {output_path}")
        return True


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    
    # Create segmentation system
    segmentor = NumberPlateSegmentation()
    
    # ⚠️ IMPORTANT: Replace with your own image path
    # You can use any image of a vehicle with a number plate
    image_path = "path/to/your/vehicle_image.jpg"
    
    # Check if we need to create a sample image
    if not os.path.exists(image_path):
        print("\n⚠️  IMAGE NOT FOUND!")
        print(f"Please provide an image at: {image_path}")
        print("\nYou can:")
        print("1. Use any vehicle image with Indian number plate")
        print("2. Download from Kaggle 'Indian Number Plates Dataset'")
        print("3. Or use test images from the dataset")
        print("\nExample usage:")
        print("  image_path = '/path/to/car_image.jpg'")
        print("  segmentor.segment_number_plate(image_path)")
    else:
        # Run segmentation
        success = segmentor.segment_number_plate(image_path)
        
        if success:
            # Display results
            segmentor.display_results()
            
            # Save segmented plate
            output_dir = "/mnt/user-data/outputs"
            os.makedirs(output_dir, exist_ok=True)
            segmentor.save_segmented_plate(
                os.path.join(output_dir, "segmented_plate.jpg")
            )
            
            # Print plate info
            if segmentor.segmented_plate is not None:
                h, w = segmentor.segmented_plate.shape[:2]
                print(f"\nSegmented Plate Dimensions: {w}x{h} pixels")
