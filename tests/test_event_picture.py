"""Test for the plain event picture of E10 (event_picture.py).

CHECKS
  * brighter events give a lighter pixel, darker events a darker one, none gives middle grey
  * equal numbers of both cancel out
  * x and y are not swapped
  * only the query window counts, an empty one is refused

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_event_picture.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest
import numpy as np
from reloc.event_picture import EventPicture

class Picture(unittest.TestCase):
    def test_values(self):
        events=np.array([[0,2,1,1],[0,0,0,0],[0,1,0,1],[0,1,0,0]],float)     # time, x, y, polarity
        image=EventPicture(4,3).reconstruct([np.array([[0,3,2,1]],float),events])
        self.assertEqual((image.shape,image.dtype),((3,4),np.uint8))
        self.assertEqual((image[1,2],image[0,0],image[0,1],image[2,3]),(255,0,128,128))
    def test_empty(self):
        with self.assertRaises(ValueError): EventPicture(4,3).reconstruct([np.empty((0,4))])

if __name__=='__main__': unittest.main()
