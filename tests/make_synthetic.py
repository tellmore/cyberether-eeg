"""Create a 30 second, 4 channel BrainVision fixture with known tones and an event, plus a copy
whose markers score the three 10 s thirds as sleep stages W, N3 and R, and a 60 s, 250 Hz Cz
recording with sleep spindles (13 Hz, 1.2 s) planted at 12.3, 25.1, 38.4 and 51.0 s, and a 100 s, 250 Hz
Fz/Pz recording with evoked responses to two stimulus types."""
from pathlib import Path
import math
import random
import struct
import sys
dest=Path(sys.argv[1]); dest.mkdir(parents=True,exist_ok=True)
(dest/'synthetic.vhdr').write_text('''Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
Codepage=UTF-8
DataFile=synthetic.eeg
MarkerFile=synthetic.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels=4
SamplingInterval=1000
[Binary Infos]
BinaryFormat=IEEE_FLOAT_32
[Channel Infos]
Ch1=C3,,1,µV
Ch2=Cz,,1,µV
Ch3=C4,,1,µV
Ch4=O1,,1,µV
''',encoding='utf-8')
(dest/'synthetic.vmrk').write_text('''Brain Vision Data Exchange Marker File, Version 1.0
[Common Infos]
DataFile=synthetic.eeg
[Marker Infos]
Mk1=Stimulus,Test event,2001,1,-1
''',encoding='utf-8')
header=(dest/'synthetic.vhdr').read_text(encoding='utf-8')
(dest/'synthetic-staged.vhdr').write_text(header.replace('MarkerFile=synthetic.vmrk','MarkerFile=synthetic-staged.vmrk'),encoding='utf-8')
(dest/'synthetic-staged.vmrk').write_text('''Brain Vision Data Exchange Marker File, Version 1.0
[Common Infos]
DataFile=synthetic.eeg
[Marker Infos]
Mk1=Comment,Sleep stage W,1,10000,0
Mk2=Comment,Sleep stage N3,10001,10000,0
Mk3=Comment,Sleep stage R,20001,10000,0
''',encoding='utf-8')
with (dest/'synthetic.eeg').open('wb') as f:
    for i in range(30000):
        f.write(struct.pack('<4f',*(100*math.sin(2*math.pi*hz*i/1000) for hz in (10,15,20,5))))
# Spindle fixture: noise (SD 8 uV, fixed seed), a 1 Hz delta wave (30 uV) and 30 uV spindles with
# 0.3 s cosine tapers, plus one marker at 30 s. The plugin's detector finds exactly these four.
# Slow oscillations: one 0.8 Hz cycle of 100 uV, trough first, at 5.5, 24.0 (its up-state reaching into the
# 25.1 s spindle) and 44.5 s; the slow-wave detector finds exactly these three.
(dest/'synthetic-spindles.vhdr').write_text('''Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
Codepage=UTF-8
DataFile=synthetic-spindles.eeg
MarkerFile=synthetic-spindles.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels=1
SamplingInterval=4000
[Binary Infos]
BinaryFormat=IEEE_FLOAT_32
[Channel Infos]
Ch1=Cz,,1,µV
''',encoding='utf-8')
(dest/'synthetic-spindles.vmrk').write_text('''Brain Vision Data Exchange Marker File, Version 1.0
[Common Infos]
DataFile=synthetic-spindles.eeg
[Marker Infos]
Mk1=Comment,Arousal,7501,1,0
''',encoding='utf-8')
rng=random.Random(7)
with (dest/'synthetic-spindles.eeg').open('wb') as f:
    for i in range(60*250):
        t=i/250
        v=rng.gauss(0,8)+30*math.sin(2*math.pi*t)
        for start in (5.5,24.0,44.5):
            if start<=t<start+1.25:
                v-=100*math.sin(2*math.pi*0.8*(t-start))
        for onset in (12.3,25.1,38.4,51.0):
            if onset<=t<onset+1.2:
                edge=min(t-onset,onset+1.2-t)/1.2
                v+=30*(.5-.5*math.cos(4*math.pi*edge) if edge<.25 else 1)*math.sin(2*math.pi*13*t)
        f.write(struct.pack('<f',v))
# ERP fixture: 32 stimuli every 3 s from 2 s, alternating S  1 and S  2, in noise (SD 5 uV, fixed seed).
# S  1 evokes a positive peak at 300 ms (Gaussian, SD 50 ms; Pz 10 uV, Fz 4 uV), S  2 a negative peak of
# 8 uV at 170 ms on both. Two S  1 epochs (the 3rd and 7th S  1) hold a 400 uV artefact, to be rejected.
(dest/'synthetic-erp.vhdr').write_text('''Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
Codepage=UTF-8
DataFile=synthetic-erp.eeg
MarkerFile=synthetic-erp.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels=2
SamplingInterval=4000
[Binary Infos]
BinaryFormat=IEEE_FLOAT_32
[Channel Infos]
Ch1=Fz,,1,µV
Ch2=Pz,,1,µV
''',encoding='utf-8')
onsets=[2+3*k for k in range(32)]
markers=''.join(f'Mk{k+1}=Stimulus,S  {1+k%2},{int(t*250)+1},1,0\n' for k,t in enumerate(onsets))
(dest/'synthetic-erp.vmrk').write_text('Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\n'
    'DataFile=synthetic-erp.eeg\n[Marker Infos]\n'+markers,encoding='utf-8')
rng=random.Random(11)
artefacts={onsets[4]+0.4,onsets[12]+0.4} # the 3rd and 7th S  1 epochs
with (dest/'synthetic-erp.eeg').open('wb') as f:
    for i in range(100*250):
        t=i/250
        fz,pz=rng.gauss(0,5),rng.gauss(0,5)
        k=int((t-2)//3)
        if 0<=k<32:
            dt=t-onsets[k]
            if k%2==0:
                bump=math.exp(-0.5*((dt-0.3)/0.05)**2)
                fz+=4*bump; pz+=10*bump
            else:
                bump=math.exp(-0.5*((dt-0.17)/0.04)**2)
                fz-=8*bump; pz-=8*bump
        if any(abs(t-a)<0.02 for a in artefacts):
            fz+=400; pz+=400
        f.write(struct.pack('<2f',fz,pz))
print(dest/'synthetic.vhdr')
