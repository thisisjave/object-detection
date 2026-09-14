# Real-Time Visual Intelligence Engine

A real-time object detection system powered by YOLOv3 (You Only Look Once). This project provides computer vision capabilities for detecting and identifying objects in images and video streams with high accuracy and performance.

## Overview

The Real-Time Visual Intelligence Engine is built to perform object detection using deep learning techniques. It leverages the power of YOLOv3, a state-of-the-art object detection algorithm that can detect multiple classes of objects in real-time.

## Technologies Used

- **YOLOv3** - A single-stage object detection framework that provides real-time detection with high accuracy
- **Python** - Core programming language for the project
- **OpenCV** - Computer vision library for image and video processing
- **NumPy** - Numerical computing library for array operations
- **Darknet** - Deep learning framework used by YOLOv3

## Prerequisites

Before setting up the project, ensure you have the following installed:

- Python 3.7 or higher
- pip (Python package manager)
- Git

## Project Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/thisisjave/real-time-visual-intelligence-engine.git
cd real-time-visual-intelligence-engine
```

### Step 2: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Common dependencies include:
- opencv-python
- numpy

### Step 3: Download YOLOv3 Weights

The pretrained YOLOv3 weights file is not included in the repository because it exceeds GitHub's file size limit (approximately 236 MB).

Download the weights from one of these sources:

Option 1 - Official YOLOv3 Weights:
```
https://pjreddie.com/media/files/yolov3.weights
```

Option 2 - Alternative Source (Darknet Repository):
```
https://github.com/pjreddie/darknet/blob/master/README.md
```

After downloading, place the `yolov3.weights` file in the project root directory.

### Step 4: Verify Project Structure

Ensure your project directory structure looks like this:

```
real-time-visual-intelligence-engine/
├── object.py
├── yolov3.cfg
├── yolov3.weights
├── coco.names
├── requirements.txt
└── README.md
```

## How It Works

### Object Detection Pipeline

1. **Input Processing** - The system accepts images or video streams as input
2. **Model Loading** - YOLOv3 model is loaded with pre-trained weights and configuration
3. **Forward Pass** - Input is processed through the neural network
4. **Detection** - Objects are detected with bounding boxes, class labels, and confidence scores
5. **Output** - Results are displayed or saved with visualizations

### Key Components

- **yolov3.cfg** - Configuration file that defines the neural network architecture
- **yolov3.weights** - Pre-trained weights file containing learned model parameters
- **coco.names** - File containing the 80 COCO dataset class names for object detection
- **object.py** - Main Python script that orchestrates the detection pipeline

## Running the Application

To start the object detection system:

```bash
python object.py
```

The application will process input according to the configuration in object.py (e.g., webcam feed, image file, or video file).

## Output

The system will display:
- Bounding boxes around detected objects
- Class labels for identified objects
- Confidence scores indicating detection accuracy

## Configuration

You can modify the following parameters in the object.py file to customize detection behavior:

- Confidence threshold - Minimum confidence score for detection
- NMS threshold - Non-maximum suppression threshold to filter overlapping detections
- Input source - Webcam, image file, or video file
- Output format - Display on screen, save to file, or stream

## Supported Object Classes

The COCO dataset includes 80 object classes such as:
- Person, Car, Dog, Cat
- Bicycle, Motorcycle, Bus, Truck
- Bird, Backpack, Bottle, Chair
- And many more...

For the complete list of classes, see the coco.names file.

## Performance Considerations

- YOLOv3 is optimized for real-time performance
- GPU acceleration is recommended for faster processing
- Frame rate depends on input resolution and hardware capabilities
- Adjust confidence thresholds to balance detection quality and speed

## Troubleshooting

- If the model fails to load, verify yolov3.weights is in the correct location
- Ensure all dependencies are properly installed
- Check that your Python version is 3.7 or higher

## License

Please refer to the YOLOv3 and Darknet licensing terms for usage rights.

## References

- YOLOv3 Paper: https://arxiv.org/abs/1804.02767
- Darknet Framework: https://github.com/pjreddie/darknet
- COCO Dataset: https://cocodataset.org/

## Contributing

Feel free to contribute to this project by submitting pull requests or reporting issues.
