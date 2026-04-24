"""
PRACTICAL EXAMPLES & TEST CASES
================================
Real-world usage examples and test scenarios
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# EXAMPLE 1: Simple Batch Processing
# ============================================================

def example_batch_processing():
    """
    Process multiple images at once
    """
    print("EXAMPLE 1: Batch Processing Multiple Images")
    print("="*60)
    
    from complete_pipeline import CompleteNumberPlateRecognizer
    
    # Directory containing vehicle images
    images_dir = "path/to/vehicle/images"
    
    if not os.path.exists(images_dir):
        print("⚠️  Directory not found. Creating test scenario...")
        return
    
    results = []
    
    for image_file in os.listdir(images_dir):
        if image_file.endswith(('.jpg', '.png', '.jpeg')):
            image_path = os.path.join(images_dir, image_file)
            
            print(f"\nProcessing: {image_file}")
            
            recognizer = CompleteNumberPlateRecognizer()
            if recognizer.run_pipeline(image_path, save_output=False):
                results.append({
                    'filename': image_file,
                    'plate': recognizer.recognized_text,
                    'status': 'success'
                })
                print(f"✓ Result: {recognizer.recognized_text}")
            else:
                results.append({
                    'filename': image_file,
                    'plate': None,
                    'status': 'failed'
                })
                print("❌ Failed to recognize")
    
    # Save results to file
    with open('batch_results.txt', 'w') as f:
        for result in results:
            f.write(f"{result['filename']}: {result['plate']}\n")
    
    print(f"\n✓ Processed {len(results)} images")
    print(f"  Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"  Failed: {sum(1 for r in results if r['status'] == 'failed')}")


# ============================================================
# EXAMPLE 2: Real-time Detection from Webcam
# ============================================================

def example_webcam_detection():
    """
    Real-time number plate detection from webcam
    """
    print("\nEXAMPLE 2: Real-time Webcam Detection")
    print("="*60)
    
    from plate_segmentation import NumberPlateSegmentation
    
    # Initialize segmentor
    segmentor = NumberPlateSegmentation()
    
    # Open webcam (0 = default camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    successful_detections = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to read frame")
            break
        
        frame_count += 1
        
        # Resize for faster processing
        frame_resized = cv2.resize(frame, (640, 480))
        
        # Try to segment plate
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw potential plate regions
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h != 0 else 0
                
                if 2.5 < aspect_ratio < 6 and w > 100 and h > 30:
                    cv2.rectangle(frame_resized, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    successful_detections += 1
        
        # Display info
        cv2.putText(frame_resized, f'Frames: {frame_count}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame_resized, f'Detections: {successful_detections}', (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Plate Detection', frame_resized)
        
        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('s'):
            cv2.imwrite(f'captured_frame_{frame_count}.jpg', frame_resized)
            print(f"✓ Saved frame {frame_count}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n✓ Detection complete")
    print(f"  Total frames: {frame_count}")
    print(f"  Successful detections: {successful_detections}")


# ============================================================
# EXAMPLE 3: Custom Thresholding Comparison
# ============================================================

def example_thresholding_comparison():
    """
    Compare different thresholding techniques
    """
    print("\nEXAMPLE 3: Thresholding Techniques Comparison")
    print("="*60)
    
    image_path = "path/to/vehicle_image.jpg"
    
    if not os.path.exists(image_path):
        print("⚠️  Image not found. Skipping example.")
        return
    
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Otsu's Thresholding
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Method 2: Simple Thresholding
    _, simple = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Method 3: Adaptive Thresholding
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    
    # Method 4: Adaptive with mean
    adaptive_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
    
    # Display comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(gray, cmap='gray')
    axes[0, 1].set_title('Grayscale')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(otsu, cmap='gray')
    axes[0, 2].set_title("Otsu's Thresholding")
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(simple, cmap='gray')
    axes[1, 0].set_title('Simple Threshold (127)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(adaptive, cmap='gray')
    axes[1, 1].set_title('Adaptive (Gaussian)')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(adaptive_mean, cmap='gray')
    axes[1, 2].set_title('Adaptive (Mean)')
    axes[1, 2].axis('off')
    
    plt.suptitle('Thresholding Techniques Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    print("✓ Comparison displayed")


# ============================================================
# EXAMPLE 4: Visualize Segmentation Steps
# ============================================================

def example_step_by_step_segmentation():
    """
    Visualize each segmentation step in detail
    """
    print("\nEXAMPLE 4: Step-by-Step Segmentation Visualization")
    print("="*60)
    
    image_path = "path/to/vehicle_image.jpg"
    
    if not os.path.exists(image_path):
        print("⚠️  Image not found. Skipping example.")
        return
    
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Step 1: Original
    step1 = image
    
    # Step 2: Grayscale + Blur
    step2 = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Step 3: Thresholding
    _, step3 = cv2.threshold(step2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Step 4: Morphological closing
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    step4 = cv2.morphologyEx(step3, cv2.MORPH_CLOSE, kernel)
    
    # Step 5: Morphological opening
    step5 = cv2.morphologyEx(step4, cv2.MORPH_OPEN, kernel)
    
    # Step 6: Edge detection
    step6 = cv2.Canny(step5, 100, 200)
    
    # Step 7: Dilation
    step7 = cv2.dilate(step6, kernel, iterations=2)
    
    # Display all steps
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Segmentation Pipeline - Step by Step', fontweight='bold', fontsize=14)
    
    steps = [
        ('Original Image', step1, False),
        ('Blur + Grayscale', step2, True),
        ('Thresholding', step3, True),
        ('Morphological Close', step4, True),
        ('Morphological Open', step5, True),
        ('Canny Edge Detection', step6, True),
        ('Dilation', step7, True),
    ]
    
    for idx, (title, img, is_gray) in enumerate(steps):
        ax = axes[idx // 4, idx % 4]
        if is_gray:
            ax.imshow(img, cmap='gray')
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontweight='bold')
        ax.axis('off')
    
    # Hide empty subplot
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Step-by-step visualization complete")


# ============================================================
# EXAMPLE 5: Performance Benchmarking
# ============================================================

def example_performance_benchmark():
    """
    Benchmark system performance
    """
    print("\nEXAMPLE 5: Performance Benchmarking")
    print("="*60)
    
    import time
    from complete_pipeline import CompleteNumberPlateRecognizer
    
    image_path = "path/to/vehicle_image.jpg"
    
    if not os.path.exists(image_path):
        print("⚠️  Image not found. Creating test image...")
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        image_path = "test_image.jpg"
        cv2.imwrite(image_path, test_image)
    
    print("\nBenchmarking on image: " + image_path)
    print("-" * 60)
    
    # Warmup run
    print("Warming up...")
    recognizer = CompleteNumberPlateRecognizer()
    recognizer.load_image(image_path)
    
    # Multiple runs
    num_runs = 5
    times = []
    
    for run_num in range(num_runs):
        print(f"\nRun {run_num + 1}/{num_runs}...")
        
        recognizer = CompleteNumberPlateRecognizer()
        
        start_time = time.time()
        success = recognizer.run_pipeline(image_path, save_output=False)
        end_time = time.time()
        
        elapsed = end_time - start_time
        times.append(elapsed)
        
        print(f"  Time: {elapsed:.4f} seconds")
    
    # Calculate statistics
    avg_time = np.mean(times)
    min_time = np.min(times)
    max_time = np.max(times)
    std_time = np.std(times)
    
    print("\n" + "="*60)
    print("PERFORMANCE STATISTICS")
    print("="*60)
    print(f"Average Time: {avg_time:.4f} seconds")
    print(f"Min Time:     {min_time:.4f} seconds")
    print(f"Max Time:     {max_time:.4f} seconds")
    print(f"Std Dev:      {std_time:.4f} seconds")
    print(f"FPS:          {1/avg_time:.2f} frames/second")
    print("="*60)


# ============================================================
# EXAMPLE 6: Character Extraction Analysis
# ============================================================

def example_character_extraction_analysis():
    """
    Analyze character extraction quality
    """
    print("\nEXAMPLE 6: Character Extraction Analysis")
    print("="*60)
    
    from character_recognition import CharacterPreprocessor
    
    plate_image_path = "path/to/segmented_plate.jpg"
    
    if not os.path.exists(plate_image_path):
        print("⚠️  Segmented plate not found.")
        print("Run segmentation first to get a segmented plate.")
        return
    
    preprocessor = CharacterPreprocessor()
    preprocessor.load_plate(plate_image_path)
    
    # Preprocess
    binary = preprocessor.preprocess_plate()
    
    # Extract
    characters = preprocessor.extract_characters(binary)
    
    print(f"\nExtracted {len(characters)} characters:")
    print("-" * 60)
    
    for idx, char in enumerate(characters):
        print(f"\nCharacter {idx + 1}:")
        print(f"  Position: ({char['x']}, {char['y']})")
        print(f"  Size: {char['w']}x{char['h']}")
        print(f"  Area: {char['area']} pixels")
    
    # Normalize
    normalized = preprocessor.normalize_characters()
    
    # Visualize extracted characters
    if normalized:
        fig, axes = plt.subplots(1, len(normalized), figsize=(15, 3))
        
        if len(normalized) == 1:
            axes = [axes]
        
        for idx, char_img in enumerate(normalized):
            axes[idx].imshow(char_img)
            axes[idx].set_title(f'Char {idx+1}')
            axes[idx].axis('off')
        
        plt.suptitle('Extracted and Normalized Characters', fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    print("\n✓ Character analysis complete")


# ============================================================
# EXAMPLE 7: Testing Different Image Conditions
# ============================================================

def example_test_different_conditions():
    """
    Test system with different image conditions
    """
    print("\nEXAMPLE 7: Testing Different Image Conditions")
    print("="*60)
    
    # Create synthetic test images with different conditions
    
    def create_test_image(condition, size=(640, 480)):
        """Create a test image with specific condition"""
        image = np.ones((size[0], size[1], 3), dtype=np.uint8) * 200
        
        if condition == "normal":
            # Normal brightness
            image[:, :] = [150, 150, 150]
        elif condition == "bright":
            # Bright image
            image[:, :] = [255, 255, 255]
        elif condition == "dark":
            # Dark image
            image[:, :] = [50, 50, 50]
        elif condition == "low_contrast":
            # Low contrast
            image[:, :] = [200, 200, 200]
        elif condition == "high_contrast":
            # High contrast
            for i in range(0, size[0], 50):
                image[i:i+25, :] = [0, 0, 0]
        elif condition == "noisy":
            # Add noise
            noise = np.random.normal(0, 25, image.shape)
            image = np.clip(image + noise, 0, 255).astype(np.uint8)
        elif condition == "blurry":
            # Blur the image
            image = cv2.GaussianBlur(image, (15, 15), 0)
        
        # Add a rectangle representing plate
        cv2.rectangle(image, (100, 150), (550, 350), (255, 255, 255), 3)
        cv2.putText(image, "MH-01-AB-1234", (150, 250),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        
        return image
    
    conditions = ["normal", "bright", "dark", "low_contrast", "high_contrast", "noisy", "blurry"]
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Testing Different Image Conditions', fontweight='bold', fontsize=14)
    
    for idx, condition in enumerate(conditions):
        ax = axes[idx // 4, idx % 4]
        
        test_image = create_test_image(condition)
        ax.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Condition: {condition.upper()}', fontweight='bold')
        ax.axis('off')
        
        # Save for testing
        cv2.imwrite(f'test_{condition}.jpg', test_image)
    
    # Hide empty subplot
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Test images created")
    print("  You can now test with:")
    for condition in conditions:
        print(f"    python script.py --image test_{condition}.jpg")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("PRACTICAL EXAMPLES & TEST CASES")
    print("="*60)
    
    print("\nAvailable examples:")
    print("1. Batch Processing Multiple Images")
    print("2. Real-time Webcam Detection")
    print("3. Thresholding Techniques Comparison")
    print("4. Step-by-Step Segmentation Visualization")
    print("5. Performance Benchmarking")
    print("6. Character Extraction Analysis")
    print("7. Testing Different Image Conditions")
    print("0. Exit")
    
    choice = input("\nEnter your choice (0-7): ").strip()
    
    if choice == "1":
        example_batch_processing()
    elif choice == "2":
        print("Starting webcam... (Press 'q' to quit)")
        example_webcam_detection()
    elif choice == "3":
        example_thresholding_comparison()
    elif choice == "4":
        example_step_by_step_segmentation()
    elif choice == "5":
        example_performance_benchmark()
    elif choice == "6":
        example_character_extraction_analysis()
    elif choice == "7":
        example_test_different_conditions()
    elif choice == "0":
        print("Exiting...")
    else:
        print("Invalid choice!")
    
    print("\n" + "="*60)
    print("✓ Example complete!")
    print("="*60)

