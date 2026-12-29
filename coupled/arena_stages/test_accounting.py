"""A longer contract elsewhere must not extend the windows of other orders."""
import pandas as pd
from score import clipped_window
def test_end_of_window():
    j=pd.DataFrame(dict(start=[4.,4.,None,12.],worked_h=[8.,16.,0.,10.],gpu=[1,2,1,2],hard=[8.,8.,10.,14.]))
    c=clipped_window(j,10)
    assert list(c.worked_h)==[6.,12.,0.,0.]
    assert list(j.worked_h)==[8.,16.,0.,10.]
    assert ((c.start+c.worked_h/c.gpu-c.hard).clip(lower=0)*c.gpu).sum()==6
