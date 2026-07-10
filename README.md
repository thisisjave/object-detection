# object-detection
## Download YOLOv3 Weights

The pretrained `yolov3.weights` file is not included because it exceeds GitHub's file size limit.

Download it from:
https://pjreddie.com/media/files/yolov3.weights

or

https://github.com/pjreddie/darknet/blob/master/README.md

After downloading, place it in the project root:

```
object-detection/
│── object.py
│── yolov3.cfg
│── yolov3.weights
│── coco.names
```

Then run:

```bash
python object.py
```
