"""Create a 30 second, 4 channel BrainVision fixture with known tones and an event, plus a copy
whose markers score the three 10 s thirds as sleep stages W, N3 and R, and a 60 s, 250 Hz Cz
recording with sleep spindles (13 Hz, 1.2 s) planted at 12.3, 25.1, 38.4 and 51.0 s."""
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
print(dest/'synthetic.vhdr')
