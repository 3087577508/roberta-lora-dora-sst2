"""Typeset the final Markdown report, keeping vector graphics and links."""
from pathlib import Path
import re
import pymupdf as fitz

lines = Path('REPORT.md').read_text(encoding='utf8').splitlines()
pages = [0] + [i+1 for i,t in enumerate(lines) if t=="<!-- page -->"] + [len(lines)]
if len(pages)-1 != 8:
    raise ValueError("Expected eight pages including references")
doc = fitz.open()
navy = (.08,.18,.28)
teal = (.02,.39,.4)
white = (1,1,1)
paper = (.935,.966,.97)



def label(x,y,text,size=10,bold=False,color=navy):
    text=text.translate(str.maketrans({"“":'"',"”":'"',"’":"'","–":"-","•":"|"}))
    page.insert_text((x,y),text,fontsize=size,fontname='hebo' if bold else 'helv',color=color)


def paragraph(text,size,leading):
    global y
    words = text.split()
    line = ''
    for word in words:
        if fitz.get_text_length(line+' '+word,fontsize=size)>502:
            label(46,y,line,size)
            line = ''
            y += leading
        line = (line+' '+word).strip()
    label(46,y,line,size)
    y += leading+8


figure = 0
for num,(start,end) in enumerate(zip(pages,pages[1:]),1):
    page=doc.new_page(width=596,height=842)
    label(46,37,'CS-GY 6953    /    DEEP LEARNING                                     PROJECT 3     /     ADAPTER ALLOCATION',9,True,teal)
    page.draw_line((46,48),(550,48),color=teal,width=1)
    label(46,811,'RoBERTa-base    /    SST-2                                      Paired experiment    •    24 runs',9,False,teal)
    label(514,811,f'{num} / {len(pages)-1}',9,True,teal)
    y=80
    row=0
    for i in range(start,end):
        t=lines[i].strip().replace('**','').replace('−','-')
        if t == '<!-- page -->': continue
        if not t:
            if row: y+=19
            row=0
            continue
        if t.startswith('#'):
            if i==0:
                label(46,y,'Does LoRA need the same rank',24,True)
                label(46,y+29,'in every layer?',24,True)
                y+=56
            else:
                y+=5
                label(46,y,t.lstrip('# '),16,True,teal)
                y+=26
        elif t.startswith('!'):
            source=t.split('(')[1].split(')')[0].replace('.png','.pdf')
            with fitz.open(source) as graphic:
                width={2:395,3:355,4:432,7:410}.get(num,504)
                height=width*graphic[0].rect.height/graphic[0].rect.width
                x=(596-width)/2
                page.show_pdf_page(fitz.Rect(x,y-6,x+width,y-6+height),graphic,0)
                figure += 1
                caption = t.split("]")[0][2:]
                label(46,y+height+3,f"Figure {figure}. {caption}",9,True,teal)
                y+=height+24
        elif t.startswith('|'):
            if t.startswith('|---'): continue
            cells=[s.strip() for s in t.strip('|').split('|')]
            if not row:
                widths_now={
                    'Method':[143,175,186],
                    'Adapter weights':[95,85,104,103,64,53],
                    'Budget':[52,111,59,59,59,59,105] if len(cells)==7 else [75,115,110,110,94],
                    'Mean errors per seed':[171,88,82,81,82],
                    'SST-2 ID':[80,60,91,91,91,91]
                }[cells[0]]
            page.draw_rect((46,y-12,550,y+8),color=None,fill=navy if not row else paper if row%2 else (.98,.985,.99))
            x=46
            for cell,w in zip(cells,widths_now):
                label(x+6,y+1,cell,9.3,not row,white if not row else navy)
                x+=w
            y+=20
            row+=1
        else:
            urls = re.findall(r'\[([^\[\]]+)\]\(([^)]+)\)',t)
            for name,url in urls:
                t=t.replace(f'[{name}]({url})',name)
            top=y-11
            compact=num in (2,3,4,5,6,7,8)
            paragraph(t.removeprefix('- '),10.1 if compact else 11,13.1 if compact else 15)
            if urls:
                page.insert_link({'kind':fitz.LINK_URI,'from':fitz.Rect(46,top,550,y-7),'uri':urls[0][1]})
                page.draw_line((40,top),(40,y-10),color=teal,width=1)
            if num==8 and t.startswith('['): y+=3
    print(num,round(y))
    if y >= 805:
        raise ValueError(f"Page {num} exceeds the body area")
doc.set_metadata({'title':'Does LoRA need the same rank in every layer?'})
doc.save('REPORT.pdf',garbage=4,deflate=True)
with fitz.open('REPORT.pdf') as pdf:
    preview=fitz.open()
    p=preview.new_page(width=1000,height=710)
    for i in range(len(pdf)):
        x,y=i%4*250,i//4*355
        p.show_pdf_page(fitz.Rect(x,y,x+250,y+355),pdf,i)
    p.get_pixmap().save('report-preview.png')
