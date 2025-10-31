import cv2
import os
from datetime import datetime
from deepface import DeepFace
import pandas as pd
import numpy as np
import tempfile


DataBase_path=r"C:\Users\ASUS\FRA MODIFICATION\FRA\training images"
name=" "
attendance_marked=set()
model_name="ArcFace"
db_embeddings={}

if not os.path.exists("Attendance.csv"):
    df=pd.DataFrame(columns=["Name","Date","Time","PUNCH IN","PUNCH OUT"])
    df.to_csv("Attendance.csv",index=False)

capture=cv2.VideoCapture(0,cv2.CAP_DSHOW)

while True:
    ret,frame=capture.read()
    if not ret:
        continue
    name="NOT FOUND"
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, frame)
        result=DeepFace.find(img_path=tmp_path,db_path=DataBase_path,model_name=model_name,enforce_detection=False)
        os.remove(tmp_path)
    
        if  len(result)>0 and not result[0].empty:
            identity=result[0].iloc[0]["identity"]
            name=os.path.basename(identity).split(".")[0]
     

    except Exception as e:
       print(f"Error processing frame:{e}")
       name="NOT FOUND"

    cv2.putText(frame,name,(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    if name!="NOT FOUND":
           df=pd.read_csv("Attendance.csv")
           now=datetime.now()
           date_str=now.strftime("%Y-%m-%d")
           time_str=now.strftime("%H:%M:%S")

           record_index=df[(df["Name"]==name) & (df["Date"]==date_str)].index
           if len(record_index)==0:
               new_row=pd.DataFrame({
                   "Name":[name],
                   "Date":[date_str],
                   "Time":[time_str],
                   "PUNCH IN":[time_str],
                   "PUNCH OUT":[" "]
                })
               df=pd.concat([df,new_row],ignore_index=True)
               df.to_csv("Attendance.csv",index=False)
               print(f"[IN]{name} at {time_str} on {date_str}")
           elif df.loc[record_index[0],"PUNCH OUT"]==" ":
               df.loc[record_index[0],"PUNCH OUT"]=time_str
               df.to_csv("Attendance.csv",index=False)
               print(f"[OUT]{name} at {time_str} on {date_str}")
           else:
               print(f"Attendance already marked for {name} at {time_str} on {date_str}")
 
    cv2.imshow("Attendance System",frame)

    key=cv2.waitKey(1)&0xFF

    if key==ord("s"):
        user_name = input("Enter your name:").strip()
        if user_name:
            file_name = f"{user_name}.jpg"
            file_path = os.path.join(DataBase_path, file_name)
            cv2.imwrite(file_path, frame)

        
        embedding = DeepFace.represent(img_path=file_path, model_name=model_name, enforce_detection=False)[0]["embedding"]
        db_embeddings[user_name] = embedding

        
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        print(f"Image saved for: {user_name} at {time_str} on {date_str}")

       
    if key==ord("a"):
          break
       
capture.release()
cv2.destroyAllWindows()
