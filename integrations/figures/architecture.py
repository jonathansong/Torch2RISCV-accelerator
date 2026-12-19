#!/usr/bin/env python3
"""Draws architecture.svg (README.md, llama_vllm_framework_integration*.md) next to this file.

The PNG is the SVG rendered at 2x (Noto Sans installed), in this directory:
  google-chrome --headless --hide-scrollbars --window-size=1200,1500 \\
      --force-device-scale-factor=2 --screenshot=$PWD/architecture.png file://$PWD/architecture.svg
"""
import os
W,H=1200,1500
o=[]
F='font-family="Noto Sans"'
def t(x,y,s,sz=24,c='#14213d',w=400,a='middle'): o.append(f'<text x="{x}" y="{y}" {F} font-size="{sz}" fill="{c}" font-weight="{w}" text-anchor="{a}">{s}</text>')
def panel(x,y,w,h,f,s): o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="20" fill="{f}" stroke="{s}" stroke-width="2"/>')
def box(x,y,w,h,title,sub=(),f='#fff',s='#8d99ae',c='#14213d',c2='#4a5568'):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{f}" stroke="{s}" stroke-width="2"/>')
    n=len(sub); top=y+h/2-(28+26*n)/2
    t(x+w/2,top+23,title,27,c,700)
    for i,q in enumerate(sub): t(x+w/2,top+23+28+26*i,q,21,c2)
def arr(x1,y1,x2,y2,both=False,dash=False):
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#33415c" stroke-width="3.5" marker-end="url(#a)"'+(' marker-start="url(#a)"' if both else '')+(' stroke-dasharray="9 7"' if dash else '')+'/>')
B,G,O=('#e8f0fe','#4a7fd4'),('#e9f6ee','#3f9b64'),('#fff1e0','#e08a2b')
t(50,82,'llama.cpp and vLLM on an FPGA accelerator',46,w=700,a='start')
t(50,126,'One engine on the board; the framework runs on the board or on a host',26,'#4a5568',a='start')
# offline
panel(50,165,340,435,'#f4f4f7','#a0a6b5'); t(220,203,'Offline, on a PC',25,w=700)
box(80,225,280,86,'PyTorch / HF model'); arr(220,313,220,347)
box(80,351,280,96,'IREE compiler',['+ our backend plugin']); arr(220,449,220,483)
box(80,487,280,90,'Model bundle',['code + weights'])
# host
panel(430,165,720,435,*B); t(790,203,'x86 host',25,w=700)
box(460,225,315,120,'llama.cpp',['small patch'],s=B[1]); box(805,225,315,120,'vLLM',['plugin, source unchanged'],s=B[1])
arr(617,347,617,431); arr(962,347,962,431)
box(460,435,660,110,'Remote client',['same C interface as the engine'],s=B[1])
# board
panel(50,690,1100,740,'#f3faf5',G[1])
t(80,732,'AMD Kria KV260',27,w=700,a='start')
arr(335,579,335,914,dash=True); arr(962,547,962,751,both=True); t(944,655,'TCP (SSH tunnel)',23,'#33415c',600,'end')
t(80,764,'ARM cores, Linux',22,'#2f7a4d',600,'start')
box(430,755,345,100,'llama.cpp',['on the board, with web UI'],s=G[1]); box(805,755,315,100,'sa-llm-server',['one client'],s=G[1])
arr(602,857,602,914); arr(962,857,962,914)
box(80,918,1040,104,'Engine (libsa_llm)',['prefill / decode steps  ·  KV cache reuse  ·  prompt chunking'],f='#3f9b64',s='#2f7a4d',c='#fff',c2='#fff')
arr(600,1024,600,1055)
box(80,1059,1040,72,'IREE runtime + our device driver',s=G[1])
arr(277,1133,277,1214)
o.append(f'<rect x="64" y="1160" width="1072" height="184" rx="16" fill="{O[0]}" stroke="{O[1]}" stroke-width="2"/>')
arr(277,1133,277,1214)
t(1106,1200,'FPGA fabric',25,'#a85c0c',700,'end')
box(94,1218,366,104,'PicoRV32',['RISC-V control core'],s=O[1]); arr(462,1270,536,1270)
box(540,1218,566,104,'Systolic array, 16 × 16',['int8 matrix engine + vector units'],f='#e08a2b',s='#b8690f',c='#fff',c2='#fff')
box(64,1358,1072,56,'Shared DDR: weights and KV cache',f='#dfe5ef',s='#6b7a99')
t(600,1470,'github.com/jonathansong/Torch2RISCV-accelerator',24,'#4a5568')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'architecture.svg'),'w').write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#33415c"/></marker></defs><rect width="{W}" height="{H}" fill="#fff"/>'+''.join(o)+'</svg>')
