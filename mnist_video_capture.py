import cv2
import numpy as np
from keras.models import model_from_json

def preProcess(img):
    # Görüntüyü griye çevir ve normalize et
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = img / 255.0
    return img


with open("model_trained.json", "r") as json_file:
    loaded_model_json = json_file.read()


model = model_from_json(loaded_model_json)


model.load_weights("model_trained.h5")
print("Model yüklendi.")


model.compile(loss="categorical_crossentropy", optimizer="Adam", metrics=["accuracy"])


cap = cv2.VideoCapture(0)
cap.set(3, 480)  
cap.set(4, 480) 

while True:
    success, frame = cap.read()
    if not success:
        break
    
 
    img = cv2.resize(frame, (32,32))
    img = preProcess(img)
    img = img.reshape(1,32,32,1)
    
    # Tahmin
    predictions = model.predict(img)
    classIndex = np.argmax(predictions)      # predict_classes yerine
    probVal = np.amax(predictions)
    
  
    if probVal > 0.7:
        cv2.putText(frame, f"{classIndex} ({probVal:.2f})", (50,50),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0,255,0), 2)
    
    cv2.imshow("Rakam Siniflandirma", frame)
    
 
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
   
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    