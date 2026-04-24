"""
CHARACTER RECOGNITION FROM NUMBER PLATES USING CNN
====================================================
This module handles:
1. Preprocessing segmented plates
2. Extracting individual characters
3. Building CNN model for character recognition
4. Training and inference
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from collections import defaultdict

# Deep Learning Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import string


class CharacterPreprocessor:
    """
    Preprocess number plates and extract individual characters
    """
    
    def __init__(self):
        self.plate_image = None
        self.character_regions = []
        self.extracted_characters = []
        
    def load_plate(self, segmented_plate_path):
        """Load the segmented number plate image"""
        if isinstance(segmented_plate_path, str):
            self.plate_image = cv2.imread(segmented_plate_path)
            if self.plate_image is None:
                print(f"Error: Could not load image from {segmented_plate_path}")
                return False
        else:
            self.plate_image = segmented_plate_path.copy()
        
        print(f"✓ Plate loaded: {self.plate_image.shape}")
        return True
    
    def preprocess_plate(self):
        """
        Preprocess the plate image for character extraction
        """
        print("\n[PREPROCESSING] Cleaning plate image...")
        
        # Convert to grayscale
        gray = cv2.cvtColor(self.plate_image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to preserve edges while removing noise
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)
        
        # Apply thresholding
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        print("✓ Plate preprocessing completed")
        return binary
    
    # ============================================================
    # CHARACTER EXTRACTION USING CONTOUR DETECTION
    # ============================================================
    def extract_characters(self, binary_plate):
        """
        Extract individual characters from the number plate
        """
        print("\n[EXTRACTION] Extracting individual characters...")
        
        # Find contours
        contours, _ = cv2.findContours(binary_plate, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size (to exclude noise)
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size (characters should have minimum area)
            if area > 100 and h > 20:  # Character height should be > 20 pixels
                valid_contours.append({
                    'contour': contour,
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'area': area
                })
        
        # Sort contours left to right
        valid_contours = sorted(valid_contours, key=lambda c: c['x'])
        
        print(f"✓ Found {len(valid_contours)} characters")
        self.character_regions = valid_contours
        
        return valid_contours
    
    def visualize_characters(self):
        """Visualize extracted characters"""
        if not self.character_regions:
            print("No characters extracted yet")
            return
        
        fig, axes = plt.subplots(1, len(self.character_regions), 
                                figsize=(15, 3))
        
        if len(self.character_regions) == 1:
            axes = [axes]
        
        for idx, char_info in enumerate(self.character_regions):
            x, y, w, h = char_info['x'], char_info['y'], char_info['w'], char_info['h']
            char_img = self.plate_image[y:y+h, x:x+w]
            
            axes[idx].imshow(cv2.cvtColor(char_img, cv2.COLOR_BGR2RGB))
            axes[idx].set_title(f'Char {idx+1}', fontweight='bold')
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def normalize_characters(self, target_size=(32, 32)):
        """
        Normalize and resize character images to standard size
        """
        print(f"\n[NORMALIZATION] Resizing characters to {target_size}...")
        
        normalized_chars = []
        
        for char_info in self.character_regions:
            x, y, w, h = char_info['x'], char_info['y'], char_info['w'], char_info['h']
            char_img = self.plate_image[y:y+h, x:x+w]
            
            # Resize to standard size
            resized = cv2.resize(char_img, target_size)
            
            # Normalize pixel values to 0-1
            normalized = resized.astype(np.float32) / 255.0
            
            normalized_chars.append(normalized)
        
        self.extracted_characters = normalized_chars
        print(f"✓ Normalized {len(normalized_chars)} characters")
        
        return normalized_chars


class NumberPlateCNN:
    """
    CNN model for character recognition in number plates
    """
    
    def __init__(self, input_shape=(32, 32, 3), num_classes=36):
        """
        Initialize CNN model
        input_shape: Shape of input image (height, width, channels)
        num_classes: Number of output classes (0-9 and A-Z = 36)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.character_set = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        
    def build_model(self):
        """
        Build a simple CNN model for character recognition
        Architecture: Conv -> MaxPool -> Conv -> MaxPool -> Dense -> Dropout -> Dense
        """
        print("\n[MODEL] Building CNN architecture...")
        
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                         input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("✓ Model built successfully")
        print(f"\nModel Summary:")
        model.summary()
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=32):
        """
        Train the CNN model
        """
        print(f"\n[TRAINING] Starting training for {epochs} epochs...")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✓ Training completed")
        return self.history
    
    def predict(self, image):
        """
        Predict character from image
        image: Input image array (normalized 0-1)
        """
        if self.model is None:
            print("Error: Model not built or trained")
            return None
        
        # Add batch dimension if needed
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        prediction = self.model.predict(image, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        character = self.character_set[predicted_class]
        
        return {
            'character': character,
            'confidence': float(confidence),
            'probabilities': prediction[0]
        }
    
    def predict_plate(self, character_images):
        """
        Predict entire number plate from character images
        """
        recognized_text = ""
        confidences = []
        
        for char_img in character_images:
            result = self.predict(char_img)
            if result:
                recognized_text += result['character']
                confidences.append(result['confidence'])
        
        avg_confidence = np.mean(confidences) if confidences else 0
        
        return {
            'plate_number': recognized_text,
            'confidence': float(avg_confidence),
            'character_confidences': confidences
        }
    
    def plot_training_history(self):
        """Plot training and validation metrics"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in self.history.history:
            axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Model Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()


# ============================================================
# UTILITY FUNCTIONS FOR DATA GENERATION
# ============================================================

def create_synthetic_dataset(num_samples_per_class=100, image_size=(32, 32)):
    """
    Create a synthetic dataset for demonstration
    In real scenario, use actual SVHN or character datasets
    """
    print("\n[DATASET] Creating synthetic character dataset...")
    
    characters = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    X_data = []
    y_data = []
    
    for class_idx, char in enumerate(characters):
        for _ in range(num_samples_per_class):
            # Create random character-like image
            img = np.random.randint(100, 200, (image_size[0], image_size[1], 3), 
                                   dtype=np.uint8)
            
            # Add some structure (random rectangles, lines)
            x1, y1 = np.random.randint(0, 15, 2)
            x2, y2 = np.random.randint(16, 32, 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 1)
            
            # Normalize
            img_normalized = img.astype(np.float32) / 255.0
            
            X_data.append(img_normalized)
            y_data.append(class_idx)
    
    X_data = np.array(X_data)
    y_data = tf.keras.utils.to_categorical(y_data, num_classes=36)
    
    print(f"✓ Created dataset with shape: {X_data.shape}")
    return X_data, y_data


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("CHARACTER RECOGNITION PIPELINE")
    print("="*60)
    
    # Step 1: Preprocess plate image
    preprocessor = CharacterPreprocessor()
    
    # Load a segmented plate (from previous step)
    plate_image_path = "path/to/segmented_plate.jpg"
    
    if os.path.exists(plate_image_path):
        preprocessor.load_plate(plate_image_path)
        
        # Preprocess
        binary_plate = preprocessor.preprocess_plate()
        
        # Extract characters
        characters = preprocessor.extract_characters(binary_plate)
        
        # Visualize
        preprocessor.visualize_characters()
        
        # Normalize
        normalized_chars = preprocessor.normalize_characters()
        
    else:
        print(f"⚠️  Segmented plate not found at: {plate_image_path}")
        print("\nCreating synthetic dataset for demonstration...")
        
        # Create synthetic data
        X_data, y_data = create_synthetic_dataset(num_samples_per_class=50)
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X_data, y_data, test_size=0.2, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=42
        )
        
        # Step 2: Build and train CNN model
        cnn = NumberPlateCNN(input_shape=(32, 32, 3), num_classes=36)
        cnn.build_model()
        
        # Train model
        print("\n[TRAINING] Training on synthetic data...")
        cnn.train(X_train, y_train, X_val, y_val, epochs=10, batch_size=32)
        
        # Plot training history
        cnn.plot_training_history()
        
        # Step 3: Test on sample characters
        print("\n[INFERENCE] Testing on sample characters...")
        test_sample = X_test[0]
        result = cnn.predict(test_sample)
        print(f"Predicted: {result['character']} (Confidence: {result['confidence']:.4f})")
        
        # Step 4: Evaluate
        print("\n[EVALUATION] Evaluating on test set...")
        test_loss, test_accuracy = cnn.model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

