import cv2
import os

directoryPathOfHaarCascadeFiles = os.path.join(cv2.data.haarcascades)
cascadeForFace = cv2.CascadeClassifier(os.path.join(directoryPathOfHaarCascadeFiles, "haarcascade_frontalface_default.xml"))
cascadeForEyes = cv2.CascadeClassifier(os.path.join(directoryPathOfHaarCascadeFiles, "haarcascade_eye.xml"))

camera_capture = cv2.VideoCapture(0)
assert camera_capture.isOpened(), "Unable to open the camera."


capturedImage = camera_capture.read()[1]

if capturedImage is None:
    print("No captured image detected.")
    exit()

grayscaleImage = cv2.cvtColor(capturedImage, cv2.COLOR_BGR2GRAY)


facesInCapturedImage = cascadeForFace.detectMultiScale(grayscaleImage, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))


if facesInCapturedImage is not None and len(facesInCapturedImage)> 0:
	xCoordinateTopLeftOfFace = facesInCapturedImage[0][0]
	yCoordinateTopLeftOfFace = facesInCapturedImage[0][1]
	face_width = facesInCapturedImage[0][2]
	face_height = facesInCapturedImage[0][3]    
	faceCenterXCoordinate=xCoordinateTopLeftOfFace+face_width // 2
	faceCenterYCoordinate=yCoordinateTopLeftOfFace+face_height // 2
	if(face_width>=face_height):
		radiusOfFace=face_width//2
	else:
		radiusOfFace=face_height//2
	cv2.circle(capturedImage, (faceCenterXCoordinate, faceCenterYCoordinate), radiusOfFace, (0, 255, 0), 4, cv2.LINE_AA)
	topRowOfFace=yCoordinateTopLeftOfFace
	bottomRowOfFace = yCoordinateTopLeftOfFace + face_height
	leftMostColumnOfFace = xCoordinateTopLeftOfFace
	rightMostColumnOfFace = xCoordinateTopLeftOfFace + face_width
	grayScaleFaceDetected=grayscaleImage[topRowOfFace:bottomRowOfFace, leftMostColumnOfFace:rightMostColumnOfFace]
	eyesInCapturedImage=cascadeForEyes.detectMultiScale(grayScaleFaceDetected)
	if(eyesInCapturedImage is not None and len(eyesInCapturedImage)>0):
		eyeLeftCornerXCoordinate=eyesInCapturedImage[0][0]
		eyeLeftCornerYCoordinate=eyesInCapturedImage[0][1]
		eye_width=eyesInCapturedImage[0][2]
		eye_height=eyesInCapturedImage[0][3]
		cv2.rectangle(capturedImage, (xCoordinateTopLeftOfFace + eyeLeftCornerXCoordinate, yCoordinateTopLeftOfFace + eyeLeftCornerYCoordinate), (xCoordinateTopLeftOfFace + eyeLeftCornerXCoordinate + eye_width, yCoordinateTopLeftOfFace + eyeLeftCornerYCoordinate + eye_height), (0, 0, 255), 2)
		if(len(eyesInCapturedImage)==2):
			eyeLeftCornerXCoordinate=eyesInCapturedImage[1][0]
			eyeLeftCornerYCoordinate=eyesInCapturedImage[1][1]
			eye_width=eyesInCapturedImage[1][2]
			eye_height=eyesInCapturedImage[1][3]
			cv2.rectangle(capturedImage, (xCoordinateTopLeftOfFace + eyeLeftCornerXCoordinate, yCoordinateTopLeftOfFace + eyeLeftCornerYCoordinate), (xCoordinateTopLeftOfFace + eyeLeftCornerXCoordinate + eye_width, yCoordinateTopLeftOfFace + eyeLeftCornerYCoordinate + eye_height), (0, 0, 255), 2)


cv2.putText(capturedImage, "this is me", (40, 100), cv2.FONT_HERSHEY_TRIPLEX, 3, (255, 0, 0))

cv2.imshow("detection of the face and eyes",capturedImage)

cv2.imwrite("this_is_me.png", capturedImage)

cv2.waitKey(0)
camera_capture.release()
cv2.destroyAllWindows()

			
        
			

    
