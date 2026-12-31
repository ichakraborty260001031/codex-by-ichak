from pathlib import Path
import csv
import librosa
import numpy as np
from scipy.signal import medfilt
def background_name(file_name, label):
    name = Path(file_name).name
    prefix = label + "-"
    if not name.startswith(prefix) or "_alpha=" not in name:
        raise ValueError(f"Unexpected filename: {name}")
    return name[len(prefix):].split("_alpha=", 1)[0]

root = Path("spuraudio/test")


folder=Path("spuraudio/test")/"audio"
wav_files=sorted(folder.rglob("*.wav"))


with open("process_log_test.csv","w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["index","file-name","foreground","background"])
    for i,file in enumerate(wav_files):
        parent_name=file.parent.name
        background=background_name(file,parent_name)

        writer.writerow([i+1,file.relative_to(root).as_posix(),parent_name,background])

X=[]
for i,file in enumerate(wav_files):
    signal,sr=librosa.load(file,mono=True,sr=16000)

    """S_full,phase=librosa.magphase(librosa.stft(signal))

    noise_power=np.mean(S_full[:,:int(sr*0.1)],axis=1)
    mask=S_full>noise_power[:,None]

    mask=mask.astype(float)

    mask=medfilt(mask,kernel_size=(1,5))
    S_clean=S_full*mask

    y_clean=librosa.istft(S_clean*phase)"""
    hop = 160
    stft = librosa.stft(signal, n_fft=512, hop_length=hop)
    S_full, phase = librosa.magphase(stft)

    n_noise = max(1,min(S_full.shape[1]-1,int(0.095*sr / hop)))

    noise_power = np.mean(S_full[:,:n_noise], axis=1)
    mask = (S_full > noise_power[:, None]).astype(float)
    mask = medfilt(mask, kernel_size=(1, 5))

    S_clean=S_full*mask
    y_clean = librosa.istft(S_clean*phase,hop_length=hop,length=len(signal))


    mfccs=librosa.feature.mfcc(y=y_clean,n_mfcc=20,sr=sr,n_fft=512,hop_length=160)
    del_mfccs=librosa.feature.delta(mfccs)
    #del2_mfccs=librosa.feature.delta(mfccs,order=2)
    final_mfccs=np.concatenate((mfccs,del_mfccs))
    mean=np.mean(final_mfccs,axis=1)
    mean=mean/np.linalg.norm(mean)
    std=np.std(final_mfccs,axis=1)
    std=std/np.linalg.norm(std)
    features=np.concatenate((mean,std))
    X.append(features)

X=np.array(X,dtype=np.float32)
np.save("mfccs_delta_with_mean_n_std_filt_final_for_test.npy",X)

        
