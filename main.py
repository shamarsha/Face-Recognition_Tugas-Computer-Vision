# pip install deepface opencv-python pandas pytz tf-keras

import cv2, os, pandas as pd, pytz
from datetime import datetime
from deepface import DeepFace

# Konfigurasi dasar
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
base = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base, "data")
absen_path = os.path.join(data_path, "attendance.csv")

# File absensi
if not os.path.exists(absen_path):
    pd.DataFrame(columns=["Nama","Tanggal","Waktu"]).to_csv(absen_path, index=False)

def simpan(nama):
    zona = pytz.timezone("Asia/Jakarta")
    now = datetime.now(zona)
    tgl, wkt = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    df = pd.read_csv(absen_path)
    if not ((df["Nama"]==nama)&(df["Tanggal"]==tgl)).any():
        df.loc[len(df)] = [nama,tgl,wkt]
        df.to_csv(absen_path, index=False)
        print(f"{nama} hadir {tgl} {wkt} WIB")

# Kamera & deteksi
cam = cv2.VideoCapture(0)
face = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
print("Kamera aktif. Tekan 'q' untuk keluar...")

while True:
    ret, frm = cam.read()
    if not ret: break
    gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
    for (x,y,w,h) in face.detectMultiScale(gray,1.2,5,minSize=(100,100)):
        cv2.rectangle(frm,(x,y),(x+w,y+h),(0,255,0),2)
        wajah = frm[y:y+h,x:x+w]; cv2.imwrite("temp.jpg", wajah)
        try:
            res = DeepFace.find(img_path="temp.jpg", db_path=data_path, model_name="Facenet", enforce_detection=False)
            if len(res)>0 and len(res[0])>0:
                nama = os.path.splitext(os.path.basename(res[0].iloc[0]["identity"]))[0]
                cv2.putText(frm,nama,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)
                simpan(nama)
            else:
                cv2.putText(frm,"Wajah tidak dikenali",(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
        except: cv2.putText(frm,"Error",(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
    if len(face.detectMultiScale(gray,1.2,5,minSize=(100,100)))==0:
        cv2.putText(frm,"Tidak ada wajah",(30,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    cv2.imshow("Presensi Wajah", frm)
    if cv2.waitKey(1)&0xFF==ord('q'): break

cam.release(); cv2.destroyAllWindows()
print("Program selesai.")
