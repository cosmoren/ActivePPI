"""Identify the fixed camera actually exposed from its static RGB background."""
import cv2
import numpy as np
from PIL import Image

class FixedViews:
    def __init__(self,run):
        self.reference={name:self.thumbnail(np.array(Image.open(run/'initial'/(name+'.png')))) for name in ('camera3','camera1','right','left')}

    @staticmethod
    def thumbnail(im):
        return cv2.resize(im,(64,48),interpolation=cv2.INTER_AREA).astype('int16')

    def identify(self,im,names):
        a=self.thumbnail(im)
        errors=[float(np.minimum(abs(a-self.reference[n]),40).mean()) for n in names]
        i=int(np.argmin(errors));return names[i] if max(errors)-min(errors)>5 else 'unknown'
