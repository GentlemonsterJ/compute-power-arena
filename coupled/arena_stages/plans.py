import json
from pathlib import Path
BASE=dict(pred='est',terms='full',terminate=True,open=True)
def store(stage,arms):
    x={stage+"_"+k:dict(BASE,**v) for k,v in arms.items()}
    (Path(stage)/'config.json').write_text(json.dumps(x,indent=2)+'\n')
if __name__=='__main__':
    store('V4',{'Open':{},'AdmissionOnly':dict(release_check=False),'Retry':dict(retry_max=2,retry_every_h=3),
    **{f'Mobile{x}':dict(overrides=dict(migration_fraction=x/100)) for x in [40,80,100]},
    **{f'Transfer{k}':dict(transfer=x) for k,x in [('0',0),('Half',0.5),('2',2)]},
    **{f'Inquiry{k}':dict(inquiry=x) for k,x in [('0',0),('Half',0.5),('2',2)]},
    **{f'Load{x}':dict(overrides=dict(target=x/100)) for x in [50,90]},
    'Cross':dict(overrides=dict(migration_fraction=1.,target=.90),transfer=.5)})
def stage5():
    from sites import SITE
    def opt(site,shares='uniform',**kw):
        return dict(sites=site,overrides=dict(shares=SITE[shares]),**kw)
    z={'A':opt('same'),'B':opt('capacity'),'C':opt('same','business'),'C55':opt('same','severe'),
       'Cdyn':dict(sites='same',overrides=dict(shares=SITE['severe'],rotation_hours=24)),
       'D':opt('efficiency'),'E':opt('classes'),'Network':opt('network'),'Base':opt('base'),
       'F':opt('combo','business')}
    for i in [1,2,3]:z['Rotate'+str(i)]=opt('combo','business',roll=i)
    store('V5',z)
if __name__=='__main__':stage5()
def stage6():
    from sites import SITE
    def arm(grid,**extra):
        return dict(sites='combo',overrides=dict(shares=SITE['business']),grid=grid,**extra)
    store('V6',{'A':arm('fixed'),'B':arm('original'),'C':arm('scaled',scale=32),'Coff':arm('scaled_fixed',scale=32),
      'D':arm('feeder',pressure='tight'),'Doff':arm('feeder_fixed',pressure='tight'),'Opf':arm('opf'),
      'Loose':arm('feeder',pressure='loose'),'Mid':arm('feeder',pressure='mid'),'Peak':arm('feeder',pressure='peak'),
      'LowBG':arm('feeder',pressure='tight',background_ratio=.25),
      'HighBG':arm('feeder',pressure='tight',background_ratio=.75),
      'Cost':arm('feeder',pressure='tight',policy='cost'),'Markup':arm('feeder',pressure='tight',policy='markup'),
      'OriginalCost':arm('original',policy='cost'),'OriginalMarkup':arm('original',policy='markup'),
      'Local':arm('feeder',pressure='tight',policy='local')})
if __name__=='__main__':stage6()
