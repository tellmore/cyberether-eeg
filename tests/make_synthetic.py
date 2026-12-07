"""Create a 30 second, 4 channel BrainVision fixture with known tones and an event, plus a copy
whose markers score the three 10 s thirds as sleep stages W, N3 and R."""
from pathlib import Path
import math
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
print(dest/'synthetic.vhdr')
