"""Turn events into a plain grey picture, without a neural network (used by E10).

WHAT IT DOES
Every pixel counts its events: brighter events add 1, darker events subtract 1. No events, or
as many of both, gives middle grey. More brighter events give a lighter pixel, more darker
events a darker one.

CONTRAST
The value that 99 % of the active pixels stay below becomes full white or black. The rule is
the same for every query and was fixed before looking at any localization result.

WHY
SuperPoint and LightGlue get this picture in the same way as the E2VID image. The comparison
shows what the reconstruction by E2VID adds. The picture has no memory: only the window of the
query is used.
"""
import numpy as np

class EventPicture:
    """Same call as e2vid.Runner: a list of event arrays (time, x, y, polarity) gives one image."""
    def __init__(self, width, height): self.width,self.height=width,height
    def reconstruct(self, windows):
        a=windows[-1]
        if not len(a): raise ValueError('Empty query window')
        pixel=a[:,2].astype(np.int64)*self.width+a[:,1].astype(np.int64)
        total=np.bincount(pixel,np.where(a[:,3]>0,1.,-1.),self.width*self.height)
        active=np.abs(total[total!=0]); top=max(np.percentile(active,99),1.) if len(active) else 1.
        return np.round(127.5+127.5*np.clip(total/top,-1,1)).astype(np.uint8).reshape(self.height,self.width)
