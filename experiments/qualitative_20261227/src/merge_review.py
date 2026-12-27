import os
from pathlib import Path as P
OUT=P(os.environ.get('FIGURES','plots'))
from pypdf import PdfReader,PdfWriter
from pathlib import Path as P
import json
names=['acquisition_final','recovery_site_b','final_comparisons','acquisition_final_detail','acquisition_final_full','recovery_contours']
header=['Acquisition and retention','LoRA expansion at site B','Final predictions','Detail view','Full test inputs','Contour view at site B']
writer=PdfWriter()
for n,title in zip(names,header):
 r=PdfReader(str(OUT/(n+'.pdf')))
 assert len(r.pages)==1
 page=r.pages[0]
 writer.add_page(page)
 writer.add_outline_item(title,len(writer.pages)-1)
 print(n,*[round(float(v),2)for v in (page.mediabox.width,page.mediabox.height)])
writer.add_metadata({'/Title':'Segmentation examples','/Author':''})
with open(OUT/'segmentation_review.pdf','wb')as fp:writer.write(fp)
