const D=/*@@DATA@@*/null;
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches;
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const sk=(x,d=1)=>Number(x).toFixed(d).replace('.',',');
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const lerp=(a,b,t)=>a+(b-a)*t;
const ease=t=>t<.5?2*t*t:1-Math.pow(-2*t+2,2)/2;
const COL={REST:'#94a3b8',WAVE_RIGHT:'#22c55e',UP:'#a855f7',DOWN:'#ec4899',FIST:'#ef4444',OPEN:'#06b6d4',THUMB_UP:'#eab308',WAVE_LEFT:'#f97316',POINT:'#84cc16',FINGERS_IN_HLAFWAY:'#14b8a6',ml:'#3b82f6',nn:'#f59e0b'};
const svg=(w,h,inner)=>`<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" role="img">${inner}</svg>`;
const T=(x,y,s,cls='',anchor='start',extra='')=>`<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}" ${extra}>${s}</text>`;
const C=D.calib;

/* ------------------------------------------------ harness */
function mkAnim(id,dur,render){
  const root=document.getElementById(id),stage=$('.stage',root);
  const tb=document.createElement('div');tb.className='tb';
  tb.innerHTML='<button class="play">▶ Play</button><button class="rst">⟲ Restart</button><input type="range" min="0" max="1000" value="0" aria-label="čas animácie"><span class="tt"></span>';
  root.insertBefore(tb,stage);
  const bp=$('.play',tb),br=$('.rst',tb),rg=$('input',tb),tt=$('.tt',tb);
  let t=0,playing=false,last=0,started=false;
  const A={
    draw(){render(clamp(t/dur,0,1),t,stage,A);rg.value=Math.round(1000*t/dur);tt.textContent=t.toFixed(1)+' / '+dur.toFixed(1)+' s'},
    play(){if(t>=dur)t=0;playing=true;last=performance.now();bp.textContent='⏸ Pause';requestAnimationFrame(step)},
    pause(){playing=false;bp.textContent='▶ Play'},
    set(u){t=dur*u;A.draw()}
  };
  function step(now){if(!playing)return;t+=(now-last)/1000;last=now;if(t>=dur){t=dur;A.draw();A.pause();return}A.draw();requestAnimationFrame(step)}
  bp.onclick=()=>playing?A.pause():A.play();
  br.onclick=()=>{t=0;A.draw();A.play()};
  rg.oninput=()=>{A.pause();t=dur*rg.value/1000;A.draw()};
  new IntersectionObserver((es)=>{es.forEach(e=>{if(e.isIntersecting&&!started){started=true;if(!RM)A.play()}})},{threshold:.25}).observe(root);
  if(RM)t=dur;
  A.draw();
  return A;
}
function btnGroup(sel,cb){const bs=$$(sel);bs.forEach(b=>b.onclick=()=>{bs.forEach(x=>x.classList.remove('on'));b.classList.add('on');cb(b)})}
function overlap(a0,a1,b0,b1){return Math.max(0,Math.min(a1,b1)-Math.max(a0,b0))}
const pc=v=>Math.round(v*100)+' %';

/* ------------------------------------------------ V1: version timeline */
const VER=[
 {k:'GRU',nm:'čisté GRU',sub:'zoo · 6 gest',c:'#9aa6b8',d:[['base','6 gest: FIST, OPEN, REST, THUMB_UP, WAVE_LEFT, WAVE_RIGHT'],['base','5 ľudí vrátane Barbory, krížová validácia po osobách (67,7 %)'],['base','okno 0,7 s, jedna odvodená kalibrácia na človeka'],['base','len model – žiadny dekodér ani brána']]},
 {k:'V1',nm:'V1',sub:'8 gest, robot',c:'#3b82f6',d:[['new','2 nové gestá: POINT a FINGERS_IN_HLAFWAY (len Dano)'],['rm','Barbora, Michal a Tomáš vynechaní z tréningu'],['new','dekodér: kĺzavý priemer 5 odpovedí'],['new','brána 0,65 / 3 / 0,3'],['chg','trénuje sa raz na všetkom, bez krížovej validácie']]},
 {k:'V2',nm:'V2',sub:'UP/DOWN, viac kalibrácií',c:'#3b82f6',d:[['chg','gestá prepísané na UP a DOWN a nahraté nanovo'],['new','tréning Dana pod 16 skutočnými sweepmi (multi-calib)'],['new','alert orientácie pásky (zrkadlovo / otočená)']]},
 {k:'V3',nm:'V3',sub:'prechody, HMM, brána',c:'#f59e0b',d:[['new','prechodové okná: zlepené prúdy REST + klip + REST, θ = 0,5'],['chg','dekodér: HMM namiesto priemeru 5'],['chg','brána 0,5 / 2 / 0,15'],['chg','12 sweepov namiesto 16'],['rm','chyba: NN okno 1,0 s v tréningu vs 0,7 s natiahnuté živo']]},
 {k:'V4',nm:'V4',sub:'rezané klipy, kalibrácia V2',c:'#f59e0b',d:[['new','70 klipov vystrihnutých z voľných nahrávok (FIST 17, OPEN 16, THUMB_UP 15, WAVE_RIGHT 22)'],['new','kalibrácia V2 voliteľná v aplikácii (V1 alebo V2)']]},
 {k:'V4W',nm:'V4W',sub:'oprava okna 0,7 s',c:'#34d399',d:[['fix','NN okno 0,7 s v tréningu aj živo → 42 vzoriek'],['chg','sada sweepov: pribudol sweep z 12-04T16:30 (V4 ho nemala)']]}];
const KN={base:'základ',new:'pribudlo',chg:'zmenené',fix:'oprava',rm:'ubudlo'};
(function(){
  let sel=0,last=-1;const det=$('#tl_d');
  const A=mkAnim('tl',5,(u,t,st)=>{
    const x=i=>80+i*148,p=u*5;let s=`<line x1="40" y1="90" x2="1010" y2="90" stroke="#2b3546" stroke-width="3"/><line x1="40" y1="90" x2="${40+(x(5)-40)*clamp(p/5,0,1)}" y2="90" stroke="#3b82f6" stroke-width="3"/>`;
    VER.forEach((v,i)=>{const on=p>=i-.001,r=on?(i===sel?14:10):4;
      s+=`<g data-v="${i}" opacity="${on?1:.25}"><circle cx="${x(i)}" cy="90" r="${r+8}" fill="transparent"/>${i===sel?`<circle cx="${x(i)}" cy="90" r="19" fill="none" stroke="#fff" stroke-width="2"/>`:''}<circle cx="${x(i)}" cy="90" r="${r}" fill="${v.c}"/>`+T(x(i),52,v.nm,'bd','middle')+T(x(i),128,v.sub,'dim sm','middle')+`</g>`});
    s+=T(40,24,'klikni na verziu ▾','dim sm');
    st.innerHTML=svg(1040,150,s);
    if(last!==sel){last=sel;const v=VER[sel];det.innerHTML='<b>'+v.nm+'</b> '+(sel?'– rozdiel oproti '+VER[sel-1].nm:'– východisko')+'<ul class="dlist">'+v.d.map(d=>`<li><span class="kind k-${d[0]}">${KN[d[0]]}</span>${d[1]}</li>`).join('')+'</ul>'}
  });
  $('#tl .stage').addEventListener('click',e=>{const g=e.target.closest('[data-v]');if(g){sel=+g.dataset.v;last=-1;A.draw()}});
})();

/* ------------------------------------------------ V2: interactive table */
(function(){
  const H=['Čisté GRU','V1','V2','V3','V4','V4W'];
  const cat=(c,l,v)=>({c,l,v});
  const ROWS=[
   cat('dáta','Gestá',['6 (FIST, OPEN, REST, THUMB_UP, WAVE_LEFT, WAVE_RIGHT)','8: + POINT, FINGERS_IN_HLAFWAY (len Dano)','8: UP a DOWN (nahraté nanovo)','8: UP a DOWN','8: UP a DOWN','8: UP a DOWN']),
   cat('dáta','Ľudia',['5 vrátane Barbory','Dano, Betka, Bruno, Miso','Dano, Betka, Bruno, Miso','Dano, Betka, Bruno, Miso','Dano, Betka, Bruno, Miso','Dano, Betka, Bruno, Miso']),
   cat('dáta','Počet okien (NN)',['2 873','26 027','28 305','100 214','151 514','151 603']),
   cat('kalibrácia','Kalibrácia pri tréningu',['jedna odvodená na človeka','jedna odvodená na človeka','Dano pod 16 skutočnými sweepmi','Dano pod 12 sweepmi','Dano pod 12 sweepmi','Dano pod 12 sweepmi']),
   cat('dáta','Tréningové okná',['len vnútri gesta','len vnútri gesta','len vnútri gesta','zlepené prúdy REST + klip + REST','prechody + 70 rezaných klipov','prechody + 70 rezaných klipov']),
   cat('okno','Okno tréning / živo',['0,7 s / –','0,7 s / 0,7 s','0,7 s / 0,7 s','1,0 s / 0,7 s natiahnuté','1,0 s / 0,7 s natiahnuté','0,7 s / 0,7 s']),
   cat('dekodér','Dekodér odpovedí',['–','kĺzavý priemer 5','kĺzavý priemer 5','HMM','HMM','HMM']),
   cat('brána','Brána (istota / počet / čas)',['–','0,65 / 3 / 0,3','0,65 / 3 / 0,3','0,5 / 2 / 0,15','0,5 / 2 / 0,15','0,5 / 2 / 0,15']),
   cat('kalibrácia','Kalibrácia v aplikácii',['–','V1','V1 + alert orientácie pásky','V1','V1 alebo V2 na výber','V1 alebo V2 na výber'])];
  let sel=5,timer=null;
  const bar=$('#tb_b');
  H.forEach((h,i)=>{const b=document.createElement('button');b.textContent=h;b.onclick=()=>{stop();sel=i;draw()};bar.appendChild(b)});
  const pl=document.createElement('button');pl.textContent='▶ Prehrať';bar.appendChild(pl);
  function stop(){if(timer){clearInterval(timer);timer=null;pl.textContent='▶ Prehrať'}}
  pl.onclick=()=>{if(timer){stop();return}sel=0;draw();pl.textContent='⏸ Zastaviť';timer=setInterval(()=>{if(sel<5){sel++;draw()}else stop()},1400)};
  function draw(){
    $$('button',bar).forEach((b,i)=>b.classList.toggle('on',i===sel));
    let h='<table><tr><th></th><th></th>'+H.map((x,i)=>`<th class="${i===sel?'sel':''}">${x}</th>`).join('')+'</tr>',n=0;
    ROWS.forEach(r=>{h+=`<tr><td class="catx">${r.c}</td><th>${r.l}</th>`+r.v.map((v,i)=>{const ch=i>0&&v!==r.v[i-1];if(i===sel&&ch)n++;return `<td class="${i===sel?'sel ':''}${ch&&i===sel?'chg':''}">${v}</td>`}).join('')+'</tr>'});
    $('#tb_t').innerHTML=h+'</table>';
    $('#tb_n').textContent=sel===0?'Čisté GRU je východisko – nie je s čím porovnať.':'Oproti predošlej verzii ('+H[sel-1]+') sa zmenilo '+n+' z '+ROWS.length+' riadkov (oranžové bunky v stĺpci '+H[sel]+').';
  }
  draw();
})();

/* ------------------------------------------------ GRU flow */
(function(){
  let Tn=60;
  const gest=['DOWN','FIST','OPEN','REST','THUMB_UP','UP','WAVE_LEFT','WAVE_RIGHT'],outv=[.02,.03,.04,.05,.02,.1,.02,.72];
  const med=C.med.WAVE_RIGHT,mx=Math.max(...med);
  const env=x=>Math.exp(-Math.pow((x-.6)/.22,2));
  const A=mkAnim('gru',9,(u,t,st)=>{
    const n=Tn,ci=Math.floor(clamp(u/.6,0,1)*(n-1)),attU=clamp((u-.6)/.2,0,1),outU=ease(clamp((u-.8)/.2,0,1));
    let s=T(20,18,'vstup: 8 kanálov × '+n+' vzoriek ('+sk(n/60,1)+' s pri 60 Hz)','bd sm');
    const lx=48,lw=232;
    for(let c=0;c<8;c++){const y0=34+c*30,amp=med[c]/mx;
      s+=T(lx-2,y0+16,'CH'+(c+1),'dim sm','end');
      let d1='',d2='';for(let k=0;k<n;k++){const v=amp*(.2+.8*env(k/n))+.07*Math.sin(k*1.7+c*2.1),x=lx+8+k/(n-1)*lw,y=y0+25-clamp(v,0,1.05)*26;const seg=(k?'L':'M')+x.toFixed(1)+' '+y.toFixed(1);d1+=seg;if(k<=ci)d2+=(d2?'L':'M')+x.toFixed(1)+' '+y.toFixed(1)}
      s+=`<path d="${d1}" fill="none" stroke="#475569" stroke-width="1"/><path d="${d2}" fill="none" stroke="${COL.ml}" stroke-width="1.8"/>`}
    const cx=lx+8+ci/(n-1)*lw;s+=`<line x1="${cx}" x2="${cx}" y1="30" y2="276" stroke="#fff" stroke-width="2"/>`+T(cx,290,'vzorka '+(ci+1)+'/'+n,'sm','middle');
    // GRU
    const gx=330;s+=`<rect x="${gx}" y="40" width="150" height="220" rx="10" fill="#3a2a12" stroke="${COL.nn}"/>`+T(gx+75,32,'GRU, 1 vrstva, 32 skrytých','bd sm','middle');
    for(let j=0;j<12;j++){const h=Math.sin(j*1.3+ci*.18)*Math.min(1,.25+ci/n*1.2)*.9,y=65+j*15;s+=(h>0?`<rect x="${gx+75}" y="${y}" width="${h*58}" height="10" fill="${COL.nn}"/>`:'')+(h<0?`<rect x="${gx+75+h*58}" y="${y}" width="${-h*58}" height="10" fill="#7c4a12"/>`:'')}
    s+=`<line x1="${gx+75}" x2="${gx+75}" y1="60" y2="248" stroke="#6b7280"/>`+T(gx+75,276,'skrytý stav h (aktualizuje sa každou vzorkou)','dim sm','middle');
    s+=`<path d="M284 150 L${gx-2} 150" stroke="${COL.ml}" stroke-width="2" ${RM?'':'class="flow"'}/>`;
    // attention
    const ax=515,aw=170;s+=`<rect x="${ax-6}" y="40" width="${aw+12}" height="220" rx="10" fill="#1a2230" stroke="#3a465c"/>`+T(ax+aw/2,32,'pozornosť: váha každého kroku','bd sm','middle');
    const w=[];let sw=0;for(let k=0;k<n;k++){const e=Math.exp(4*env(k/n));w.push(e);sw+=e}
    const wm=Math.max(...w)/sw;
    for(let k=0;k<n;k++){const h=(w[k]/sw)/wm*150*(k<=ci?1:0)*attU,x=ax+k*aw/n;s+=`<rect x="${x}" y="${230-h}" width="${Math.max(1,aw/n-1)}" height="${h}" fill="${COL.nn}" opacity=".85"/>`}
    s+=T(ax+aw/2,248,'čas v okne →','dim sm','middle');
    s+=`<path d="M482 150 L${ax-8} 150" stroke="${COL.nn}" stroke-width="2" ${RM?'':'class="flow"'}/>`;
    // softmax
    const ox=792;s+=T(ox+50,18,'softmax: 8 gest','bd sm','middle');
    gest.forEach((g,i)=>{const y=34+i*29,v=outv[i]*outU;s+=T(ox-4,y+14,g,'sm','end')+`<rect x="${ox}" y="${y}" width="78" height="19" fill="#12171e" stroke="#2a3140"/><rect x="${ox}" y="${y}" width="${v*78}" height="19" fill="${COL[g]||'#64748b'}"/>`+T(ox+82,y+14,outU>0.05?pc(v):'','sm')});
    s+=`<path d="M692 150 L${ox-80} 150" stroke="#34d399" stroke-width="2" ${RM?'':'class="flow"'}/>`;
    st.innerHTML=svg(900,300,s);
  });
  $$('#gru .ctl button').forEach(b=>b.onclick=()=>{$$('#gru .ctl button').forEach(x=>x.classList.remove('on'));b.classList.add('on');Tn=+b.dataset.t;A.draw()});
})();

/* ------------------------------------------------ 42 vs 60 */
mkAnim('t42',6,(u,t,st)=>{
  const x0=60,W=780,sc=W/60,cur=Math.floor(u*59.99);
  let s='';
  const strip=(y,n,col,title,sub)=>{s+=T(x0,y-12,title,'bd sm')+T(x0+W,y-12,sub,'dim sm','end');for(let k=0;k<n;k++){s+=`<rect x="${x0+k*sc}" y="${y}" width="${sc-1.5}" height="26" fill="${k<=cur?col:'#232a35'}"/>`}
    s+=`<line x1="${x0}" x2="${x0}" y1="${y+32}" y2="${y+40}" stroke="#6b7280"/><line x1="${x0+n*sc}" x2="${x0+n*sc}" y1="${y+32}" y2="${y+40}" stroke="#6b7280"/>`};
  strip(40,60,COL.nn,'60 vzoriek – okno 1,0 s (tréning V3 a V4)','60 vz. ÷ 60 Hz = 1,0 s');
  strip(110,42,COL.nn,'42 vzoriek – okno 0,7 s (tréning V4W a živá cesta)','42 vz. ÷ 60 Hz = 0,7 s');
  s+=T(x0,170,'Sieť má pevný počet vstupov (T). Tréning na 60 a živo 42 (alebo 0,7 s natiahnutých na 60) by bolo to isté ako poslať jej iný signál.','sm');
  s+=T(x0,190,'Dĺžka okna v sekundách = T ÷ 60 Hz. Rozdiel 1,0 s ÷ 0,7 s ≈ 1,43×.','dim sm');
  s+=`<line x1="${x0+42*sc}" x2="${x0+42*sc}" y1="30" y2="150" stroke="#fff" stroke-dasharray="4 4"/>`+T(x0+42*sc+4,62,'0,7 s','sm');
  st.innerHTML=svg(900,206,s);
});

/* ------------------------------------------------ V1 gestures + people */
mkAnim('v1f',5,(u,t,st)=>{
  const gs=['FIST','OPEN','REST','THUMB_UP','WAVE_LEFT','WAVE_RIGHT','POINT','FINGERS_IN_HLAFWAY'],pe=[['Dano',1],['Betka',1],['Bruno',1],['Miso',1],['Barbora',0],['Michal',0],['Tomáš',0]];
  let s=T(10,18,'Gestá','bd')+T(500,18,'Ľudia v tréningu','bd');
  gs.forEach((g,i)=>{const nw=i>=6,p=clamp((u-.1-(nw?.35:0)-i*.03)/.2,0,1),y=30+i*30;s+=`<g opacity="${p}"><rect x="${10+(1-p)*30}" y="${y}" width="300" height="24" rx="6" fill="${nw?'#14532d':'#232a35'}" stroke="${COL[g]}" stroke-width="2"/>`+T(22+(1-p)*30,y+16,g,'sm bd')+(nw?T(300,y+16,'nové · len Dano','sm','end','style="fill:#bbf7d0"'):'')+`</g>`});
  pe.forEach(([n,keep],i)=>{const p=clamp((u-.1-i*.04)/.2,0,1),drop=keep?0:ease(clamp((u-.65)/.25,0,1)),y=30+i*34;
    s+=`<g opacity="${p*(1-.55*drop)}"><rect x="500" y="${y+drop*6}" width="220" height="26" rx="13" fill="${keep?'#14532d':'#4b1d1d'}"/>`+T(514,y+drop*6+17,n+(keep?'':'  (vynechaný)'),'sm bd')+(drop>.5?`<line x1="506" x2="714" y1="${y+drop*6+13}" y2="${y+drop*6+13}" stroke="#fca5a5" stroke-width="2"/>`:'')+`</g>`});
  s+=T(500,288,'Model sa trénuje raz na všetkom, bez krížovej validácie.','dim sm');
  st.innerHTML=svg(900,300,s);
});

/* ------------------------------------------------ calibration: apply (5a) */
(function(){
  const sel=$('#ca_g');Object.keys(C.med).forEach(g=>{const o=document.createElement('option');o.value=g;o.textContent=g;if(g==='WAVE_LEFT')o.selected=true;sel.appendChild(o)});
  const A=mkAnim('ca',8,(u,t,st)=>{
    const g=sel.value,m=C.med[g],rest=C.rest;
    const caps=['① surový signál (medián držania, impulzy zariadenia)','② − hladina pokoja','③ ÷ (ref − pokoj) · 600 → spoločná škála','④ výsledok: toto vidí model'];
    const sg=clamp((u-.08)/.84,0,1)*3,k=Math.min(2,Math.floor(sg)),f=ease(sg-k>1?1:sg-k);
    const stage=sg<.15?0:sg<1?1:sg<2?2:3;
    const panel=(ox,ref,title,color)=>{
      const v0=m.slice(),v1=m.map((x,i)=>Math.max(0,x-rest[i])),v2=m.map((x,i)=>Math.max(0,x-rest[i])*C.target/Math.max(ref[i]-rest[i],1));
      const st3=[v0,v1,v2];const vals=m.map((_,i)=>sg>=3?v2[i]:lerp(st3[k][i],st3[k+1]?st3[k+1][i]:v2[i],f));
      const mxs=[v0,v1,v2].map(a=>Math.max(...a));const amax=(sg>=3?mxs[2]:lerp(mxs[k],mxs[Math.min(2,k+1)],f))*1.12;
      let s=`<rect x="${ox}" y="20" width="430" height="260" fill="#12171e" stroke="#2a3140" rx="6"/>`+T(ox+10,38,title,'bd');
      vals.forEach((v,i)=>{const h=Math.max(1,v/amax*190),x=ox+22+i*50;s+=`<rect x="${x}" y="${250-h}" width="40" height="${h}" fill="${color}" opacity=".9"/>`+T(x+20,244-h,Math.round(v),'sm','middle')+T(x+20,266,'CH'+(i+1),'dim sm','middle');
        if(sg<1){const yr=250-rest[i]/amax*190;s+=`<line x1="${x-2}" x2="${x+42}" y1="${yr}" y2="${yr}" stroke="#fbbf24" stroke-width="2"/>`}});
      s+=T(ox+10,54,'os 0 – '+Math.round(amax),'dim sm');
      return s+T(ox+420,38,'ref: '+ref.map(x=>Math.round(x)).join(' '),'dim sm','end','style="font-size:9.5px"');
    };
    let s=panel(10,C.ref_v1,'V1 – referencia z jedného držania','#3b82f6')+panel(460,C.ref_a,'V2 – referencia (stage A, šablóny)','#22c55e');
    s+=T(450,300,caps[stage],'bd','middle');if(sg<1)s+=T(450,316,'žltá čiarka = hladina pokoja kanála','dim sm','middle');
    st.innerHTML=svg(900,324,s);
  });
  sel.onchange=()=>A.draw();
})();

/* ------------------------------------------------ calibration: what it tracks (5b) */
mkAnim('ct',9,(u,t,st)=>{
  const gs=Object.keys(C.med),n=gs.length,gi=clamp(u/.8,0,1)*n,x0=60,W=800,y0=24,H=210;
  const all=[].concat(...gs.map(g=>C.med[g]),C.ref_v1),mx=Math.max(...all)*1.05,Y=v=>y0+H-Math.sqrt(v/mx)*H;
  let s=`<rect x="${x0-10}" y="${y0-8}" width="${W+20}" height="${H+30}" fill="#12171e" stroke="#2a3140" rx="6"/>`;
  [0,50,100,250,500,1000].forEach(v=>{if(v<=mx)s+=`<line x1="${x0-6}" x2="${x0+W}" y1="${Y(v)}" y2="${Y(v)}" stroke="#222a36"/>`+T(x0-10,Y(v)+4,v,'dim sm','end')});
  for(let c=0;c<8;c++){const cx=x0+c*100+50;
    s+=T(cx,y0+H+22,'CH'+(c+1),'dim sm','middle')+`<line x1="${cx-34}" x2="${cx+34}" y1="${Y(C.rest[c])}" y2="${Y(C.rest[c])}" stroke="#fbbf24" stroke-width="2.5"/>`;
    let mm=0;gs.forEach((g,k)=>{if(k+1<=gi+.001||k<gi){const v=C.med[g][c],pp=clamp(gi-k,0,1);mm=Math.max(mm,v);s+=`<circle cx="${cx-30+k*10}" cy="${Y(v)}" r="${4*pp+.01}" fill="${COL[g]}"/>`}});
    if(mm>0)s+=`<line x1="${cx-34}" x2="${cx+34}" y1="${Y(mm)}" y2="${Y(mm)}" stroke="#fff" stroke-dasharray="3 3"/>`;
    if(u>.85){const a=clamp((u-.85)/.15,0,1);s+=`<path d="M${cx-8} ${Y(C.ref_v1[c])-7} L${cx+8} ${Y(C.ref_v1[c])-7} L${cx} ${Y(C.ref_v1[c])+2}z" fill="#fff" opacity="${a}"/>`}}
  s+=`<g>`+gs.map((g,k)=>`<circle cx="${x0+k*118}" cy="${y0+H+44}" r="5" fill="${COL[g]}"/>`+T(x0+k*118+9,y0+H+48,g,'sm')).join('')+`</g>`;
  s+=T(x0,y0+H+68,'žltá = hladina pokoja (medián REST) · biela prerušovaná = doterajšie maximum cez gestá · biely ▼ = skutočná ref_v1 (p95 jedného držania)','dim sm');
  s+=T(x0+W,y0+4,'gestá pridané: '+Math.min(n,Math.floor(gi+.001))+' / '+n,'sm','end');
  st.innerHTML=svg(900,y0+H+82,s);
});

/* ------------------------------------------------ multi-calib (5c) */
(function(){
  let N=12;
  let seed=7;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
  const gauss=()=>{let a=rnd()||.5,b=rnd();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*b)};
  const SC=[];for(let i=0;i<16;i++)SC.push(C.ref_v1.map(r=>r*Math.exp(clamp(.35*gauss(),-.6,.6))));
  const raw=C.med.FIST,rest=C.rest;
  const A=mkAnim('cm',8,(u,t,st)=>{
    const shown=Math.min(N,Math.floor(u*(N+1.5))+1),cols=4,rows=Math.ceil(N/cols),cw=205,ch=rows===3?78:62;
    let s=T(10,16,'surový profil FIST (Dano) → kalibrovaný pod škálou č. 1…'+N,'bd sm');
    for(let i=0;i<N;i++){const gx=10+(i%cols)*(cw+14),gy=26+Math.floor(i/cols)*(ch+16),on=i<shown;
      s+=`<g opacity="${on?1:.12}"><rect x="${gx}" y="${gy}" width="${cw}" height="${ch}" fill="#12171e" stroke="${i===shown-1?'#fbbf24':'#2a3140'}"/>`+T(gx+4,gy+11,'škála '+(i+1),'dim sm');
      raw.forEach((x,c)=>{const v=Math.max(0,x-rest[c])*C.target/Math.max(SC[i][c]-rest[c],1),h=clamp(v/700,0,1)*(ch-18);s+=`<rect x="${gx+8+c*24}" y="${gy+ch-2-h}" width="19" height="${h}" fill="${COL.FIST}" opacity=".9"/>`});
      s+=`</g>`}
    const gy=26+rows*(ch+16)+4;
    // spread band
    s+=T(10,gy+10,'rozptyl hodnôt kanála medzi škálami (min – max) pre to isté gesto:','bd sm');
    for(let c=0;c<8;c++){const vs=[];for(let i=0;i<shown;i++)vs.push(Math.max(0,raw[c]-rest[c])*C.target/Math.max(SC[i][c]-rest[c],1));const lo=Math.min(...vs),hi=Math.max(...vs),x=60+c*100;
      s+=T(x+20,gy+86,'CH'+(c+1),'dim sm','middle')+`<rect x="${x}" y="${gy+72-clamp(hi/700,0,1)*55}" width="40" height="${clamp((hi-lo)/700,0,1)*55+2}" fill="${COL.ml}" opacity=".8"/>`}
    s+=T(10,gy+104,'Sieť vidí tú istú námahu ako rôzne čísla. Učí sa to, čo sa nemení – tvar profilu medzi kanálmi – a nie jednu konkrétnu škálu.','dim sm');
    st.innerHTML=svg(900,gy+114,s);
  });
  $$('#cm .ctl button').forEach(b=>b.onclick=()=>{$$('#cm .ctl button').forEach(x=>x.classList.remove('on'));b.classList.add('on');N=+b.dataset.n;A.draw()});
})();

/* ------------------------------------------------ mismatch (5d) */
mkAnim('sm',4,(u,t,st)=>{
  const f=ease(clamp((u-.1)/.6,0,1)),b=(y,lab,v,tot,col,txt)=>T(10,y+16,lab,'sm')+`<rect x="300" y="${y}" width="500" height="24" fill="#12171e" stroke="#2a3140"/><rect x="300" y="${y}" width="${v/tot*500*f}" height="24" fill="${col}"/>`+(f>.97?T(806,y+17,txt,'bd sm'):'');
  let s=T(10,16,'POINT rozpoznaný správne (okná)','bd')+b(30,'odvodená škála (tréningová)',350,350,'#22c55e','350 / 350')+b(64,'živý sweep z toho momentu',129,280,'#ef4444','129 / 280')+b(98,'z toho zamenené za FIST',151,280,'#7f1d1d','151 / 280');
  s+=T(10,150,'Model naučený na jednej škále sa pokazí, keď živá kalibrácia dá inú škálu → multi-calib v tréningu (Vizuál 5c).','dim sm');
  st.innerHTML=svg(900,164,s);
});

/* ------------------------------------------------ pipeline V2 (5e) */
mkAnim('cp',12,(u,t,st)=>{
  const N=[
   {x:20,y:20,w:210,h:70,t:['Meranie','pokoj ~5 s + každé gesto','3–5× po 3 s'],d:'Kalibračný dialóg: ComboBox CALIBRATION VERSION (V1 / V2). Každé gesto sa spraví viackrát, každé držanie sa posúdi (kontrast, úroveň).'},
   {x:260,y:20,w:210,h:70,t:['prepare()','preskoč 0,5 s a 0,3 s','okná 1,0 s, krok 0,12 s'],d:'Z každého držania sa berie ustálená časť; každé okno je označený príklad. REST okná z pokoja.'},
   {x:500,y:20,w:180,h:70,t:['Stage A (~50 ms)','kandidáti štartu:','v1 · v1_pool · templates'],d:'v1 = max p95 z držaní; v1_pool = p95 zlúčených dát; templates = vážený medián kanála mapujúci ustálené úrovne na šablóny z trénovacích dát.'},
   {x:710,y:20,w:180,h:70,t:['Výber štartu','NLL nasadeného','klasifikátora → min.'],d:'Pre každého kandidáta sa spočíta trieda-vyvážená orezaná záporná log-vierohodnosť správnej triedy (REST váha 1,5). Vyberie sa najnižšia.'},
   {x:20,y:150,w:300,h:90,t:['Stage B (15–35 s, predvolene 20 s)','coordinate descent na log-gainoch','8 kanálov + globálny, kroky 0,30 / 0,15 / 0,07','λ = 0,01, clamp 0,5 – 2×'],d:'Každé okno každého držania je príklad, nie len peak. Penalta λ·Σg² a clamp bránia pretrénovaniu pri 3 držaniach.'},
   {x:360,y:150,w:250,h:90,t:['Brána (leave-one-hold-out)','prefit bez 1 držania gesta,','skóre V2 vs V1 na vynechaných'],d:'V2 sa ponúkne iba ak je aspoň taká dobrá ako V1 (tolerancia 0,5 b.), LOHO ≥ 50 %, v-sample ≥ V1 − 2 b. a držania sa nelíšia príliš (rozptyl ≤ 45 %).'},
   {x:650,y:150,w:240,h:90,t:['Záznam kalibrácie','rest[], reference[] (tvar ako V1)','+ calibration_version 2, v1_fallback, dôvod'],d:'Ak V2 neprejde bránou, uložia sa čísla V1 a dôvod sa zobrazí. Tréning, LivePredictor aj NN worker nepotrebujú zmenu.'}];
  const act=Math.min(6,Math.floor(u*7)),fr=u*7-act;
  let s=`<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6z" fill="#64748b"/></marker></defs>`;
  const cen=n=>[n.x+n.w/2,n.y+n.h/2];
  [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6]].forEach(([a,b])=>{const A=N[a],B=N[b];let x1=A.x+A.w,y1=A.y+A.h/2,x2=B.x,y2=B.y+B.h/2;if(a===3){x1=A.x+A.w/2;y1=A.y+A.h;x2=B.x+B.w/2;y2=B.y}
    s+=`<path d="M${x1} ${y1} ${a===3?`C${x1} ${y1+30} ${x2+80} ${y2-30} ${x2+80} ${y2}`:`L${x2} ${y2}`}" stroke="#64748b" fill="none" marker-end="url(#ar)" stroke-width="1.6"/>`});
  N.forEach((n,i)=>{const on=i===act,done=i<act;s+=`<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="9" fill="${on?'#1f3a66':'#1a2230'}" stroke="${on?'#60a5fa':(done?'#22c55e':'#334155')}" stroke-width="${on?3:1.5}"/>`;n.t.forEach((l,j)=>s+=T(n.x+n.w/2,n.y+22+j*17,l,j===0?'bd':'sm','middle'))});
  const a=cen(N[act]),b=cen(N[Math.min(6,act+1)]);s+=`<circle cx="${lerp(a[0],b[0],fr)}" cy="${lerp(a[1],b[1],fr)}" r="7" fill="#fbbf24"/>`;
  const cap='▶ '+N[act].t[0]+': '+N[act].d,cut=cap.length>128?cap.lastIndexOf(' ',128):cap.length;
  s+=T(20,268,cap.slice(0,cut),'sm')+T(20,284,cap.slice(cut).trim(),'sm')+T(20,306,'Rozhodnutie na konci: V2 ≥ V1 na vynechaných držaniach → ulož V2; inak → fallback V1 + dôvod.','dim sm');
  st.innerHTML=svg(900,318,s);
});

/* ------------------------------------------------ coordinate descent (5f) */
(function(){
  const gt=[.45,-.3,.6,.1,-.2,-.95,.25,1.0],w=[1,1.2,.8,1,1.1,1,.9,1.3],lam=.01,lo=Math.log(.5),hi=Math.log(2);
  const cost=g=>g.reduce((s,x,i)=>s+w[i]*(x-gt[i])**2,0)*.4+lam*g.reduce((s,x)=>s+x*x,0);
  let g=Array(8).fill(0),best=cost(g),ev=1;const fr=[{g:g.slice(),cost:best,c:-2,ev,step:null}];
  for(const step of [.30,.15,.07]){let imp=true,guard=0;while(imp&&guard++<40){imp=false;for(const c of [0,1,2,3,4,5,6,7,-1]){for(const sgn of [1,-1]){const g2=g.slice();if(c<0)for(let i=0;i<8;i++)g2[i]+=sgn*step;else g2[c]+=sgn*step;if(g2.some(x=>x<lo||x>hi))continue;ev++;const v=cost(g2);if(v<best-1e-4){g=g2;best=v;imp=true;fr.push({g:g.slice(),cost:best,c,ev,step});break}}}}}
  mkAnim('cd',7,(u,t,st)=>{
    const i=Math.min(fr.length-1,Math.floor(u*(fr.length-1))),F=fr[i],x0=110,W=520,L=x=>x0+(Math.log(x)-Math.log(.4))/(Math.log(2.5)-Math.log(.4))*W;
    let s=`<rect x="${L(.5)}" y="20" width="${L(2)-L(.5)}" height="210" fill="#16301f" opacity=".6"/>`+T(L(.5),14,'clamp 0,5×','dim sm','middle')+T(L(2),14,'2×','dim sm','middle')+`<line x1="${L(1)}" x2="${L(1)}" y1="20" y2="230" stroke="#475569" stroke-dasharray="3 3"/>`+T(L(1),244,'1×','dim sm','middle');
    for(let c=0;c<8;c++){const y=34+c*23,gain=Math.exp(F.g[c]);s+=T(8,y+13,'CH'+(c+1),'sm')+`<rect x="${x0}" y="${y}" width="520" height="15" fill="#12171e"/><rect x="${L(Math.min(gain,1))}" y="${y}" width="${Math.abs(L(gain)-L(1))}" height="15" fill="${F.c===c?'#fbbf24':'#3b82f6'}"/>`+T(x0+W+8,y+13,'×'+sk(gain,2),'sm')}
    const y=34+8*23;s+=T(8,y+13,'globálny','sm')+`<rect x="${x0}" y="${y}" width="520" height="15" fill="#12171e"/>`+(F.c===-1?`<rect x="${x0}" y="${y}" width="520" height="15" fill="#fbbf24" opacity=".25"/>`:'');
    const cx=700,cy=40,cw=190,ch=150;s+=`<rect x="${cx}" y="${cy}" width="${cw}" height="${ch}" fill="#12171e" stroke="#2a3140"/>`+T(cx,cy-8,'cena (NLL + λΣg²)','dim sm');
    const c0=fr[0].cost,c1=fr[fr.length-1].cost;let d='';for(let k=0;k<=i;k++)d+=(k?'L':'M')+(cx+k/(fr.length-1)*cw)+' '+(cy+ch-(fr[k].cost-c1)/(c0-c1)*ch*.92-4);
    s+=`<path d="${d}" fill="none" stroke="#22c55e" stroke-width="2.4"/>`+T(cx,cy+ch+20,'vyhodnotení: '+F.ev,'sm')+T(cx,cy+ch+38,'krok: '+(F.step==null?'–':sk(F.step,2)),'sm')+T(cx,cy+ch+56,'cena '+sk(F.cost,3)+' (štart '+sk(c0,3)+')','sm');
    st.innerHTML=svg(900,264,s);
  });
})();

/* ------------------------------------------------ orientation ring (5g) */
(function(){
  let mode='mirror';
  const med=C.med.WAVE_RIGHT,mxv=Math.max(...med),p=med.map(v=>v/mxv);
  const heat=v=>{const a=clamp(v,0,1);return `rgb(${Math.round(30+a*215)},${Math.round(60+a*100)},${Math.round(120-a*80)})`};
  const A=mkAnim('or',8,(u,t,st)=>{
    const f=ease(clamp((u-.25)/.5,0,1)),R=95,cy=140;
    const ring=(cx,title,pos,col)=>{let s=T(cx,24,title,'bd','middle')+`<circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="#2a3140" stroke-dasharray="4 4"/>`;
      for(let j=0;j<8;j++){const pp=pos(j);s+=`<circle cx="${pp[0]}" cy="${pp[1]}" r="17" fill="${heat(col(j))}" stroke="#fff" stroke-width="1.2"/>`+T(pp[0],pp[1]+4,j+1,'sm bd','middle')}return s};
    const th=j=>j*Math.PI/4;
    let s=ring(170,'referenčný profil (správne nasadená páska)',j=>[170+R*Math.sin(th(j)),cy-R*Math.cos(th(j))],j=>p[j]);
    let ttl,cos;
    if(mode==='mirror'){const m=1-2*f;ttl=f<.5?'páska nasadená zrkadlovo':'poradie kanálov obrátené';
      s+=ring(560,ttl,j=>[560+R*Math.sin(th(j))*m,cy-R*Math.cos(th(j))],j=>p[(8-j)%8]);cos=lerp(.565,.94,f)}
    else{const phi=-2*Math.PI/4*(1-f);ttl=f<.5?'páska otočená o 2 pozície':'otočené späť';
      s+=ring(560,ttl,j=>{const a=th(j)+phi;return [560+R*Math.sin(a),cy-R*Math.cos(a)]},j=>p[(j-2+8)%8]);cos=null}
    s+=T(560,266,'úroveň signálu: tmavá = nízka, oranžová = vysoká','dim sm','middle');
    if(cos!=null){s+=T(790,60,'kosínusová zhoda','bd sm','middle')+`<rect x="760" y="70" width="60" height="150" fill="#12171e" stroke="#2a3140"/><rect x="760" y="${220-cos*150}" width="60" height="${cos*150}" fill="${cos>.8?'#22c55e':'#ef4444'}"/>`+T(790,240,sk(cos,2),'bd','middle')+T(790,258,f<.1?'0,54–0,59 (report)':f>.9?'0,93–0,95 (report)':'prechod','dim sm','middle')}
    else s+=T(790,120,'zhoda pre rotáciu','dim sm','middle')+T(790,138,'nie je v reporte','dim sm','middle');
    s+=T(10,290,'Princíp: ak profil kanálov nesedí s referenciou ani po zosilnení, alert vie povedať, že problém nie je model, ale nasadenie pásky.','dim sm');
    st.innerHTML=svg(900,302,s);
  });
  $$('#or .ctl button').forEach(b=>b.onclick=()=>{$$('#or .ctl button').forEach(x=>x.classList.remove('on'));b.classList.add('on');mode=b.dataset.m;A.draw()});
})();

/* ------------------------------------------------ transitions: stitched stream (6a) */
mkAnim('st',6,(u,t,st)=>{
  const gap=1.6,ramp=.25,clip=2.6,tot=gap+ramp+clip+ramp+gap,x0=40,W=820,sx=W/tot,WS=.7,step=.15,gs=gap+ramp,ge=gs+clip;
  let s=`<defs><linearGradient id="rg"><stop offset="0" stop-color="${COL.REST}"/><stop offset="1" stop-color="${COL.WAVE_RIGHT}"/></linearGradient><linearGradient id="rg2"><stop offset="0" stop-color="${COL.WAVE_RIGHT}"/><stop offset="1" stop-color="${COL.REST}"/></linearGradient></defs>`;
  s+=`<rect x="${x0}" y="40" width="${gap*sx}" height="26" fill="${COL.REST}" opacity=".6"/><rect x="${x0+gap*sx}" y="40" width="${ramp*sx}" height="26" fill="url(#rg)"/><rect x="${x0+gs*sx}" y="40" width="${clip*sx}" height="26" fill="${COL.WAVE_RIGHT}" opacity=".85"/><rect x="${x0+ge*sx}" y="40" width="${ramp*sx}" height="26" fill="url(#rg2)"/><rect x="${x0+(ge+ramp)*sx}" y="40" width="${gap*sx}" height="26" fill="${COL.REST}" opacity=".6"/>`;
  s+=T(x0+gap*sx/2,57,'REST 1,6 s','sm','middle')+T(x0+(gs+clip/2)*sx,57,'klip s gestom (ilustr. 2,6 s)','sm bd','middle','style="fill:#06210f"')+T(x0+(gap+ramp/2)*sx,36,'rampa','dim sm','middle')+T(x0+(ge+ramp/2)*sx,36,'rampa','dim sm','middle');
  const maxA=tot-WS,a=Math.floor(clamp(u,0,1)*maxA/step)*step,win0=a,share=overlap(win0,win0+WS,gs,ge)/WS;
  s+=T(x0,104,'štítok okna (podľa podielu gesta)','dim sm');
  for(let w=0;w<=a+1e-9;w+=step){const sh=overlap(w,w+WS,gs,ge)/WS,g=sh>=.5;s+=`<rect x="${x0+(w+WS)*sx-step*sx/2}" y="110" width="${step*sx}" height="14" fill="${g?COL.WAVE_RIGHT:COL.REST}" opacity="${sh>0&&sh<.5?.55:1}" ${sh>0&&sh<.5?'stroke="#fff" stroke-width=".6"':''}/>`}
  s+=`<rect x="${x0+win0*sx}" y="34" width="${WS*sx}" height="38" fill="none" stroke="#fff" stroke-width="2.5" rx="4"/>`;
  s+=T(x0,160,'podiel gesta v okne','bd sm')+`<rect x="${x0+130}" y="148" width="300" height="16" fill="#12171e" stroke="#2a3140"/><rect x="${x0+130}" y="148" width="${300*share}" height="16" fill="${COL.WAVE_RIGHT}"/><line x1="${x0+280}" x2="${x0+280}" y1="144" y2="168" stroke="#fff" stroke-dasharray="3 3"/>`+T(x0+280,180,'θ = 0,5','sm','middle')+T(x0+440,161,sk(share*100,0)+' %','bd');
  const lab=share===0?'REST (celé okno je pokoj)':(share>=.5?'WAVE_RIGHT (≥ θ)':'REST (0 < podiel < θ → ešte nie)');
  s+=T(x0+520,161,'štítok: '+lab,'bd','start',`style="fill:${share>=.5?COL.WAVE_RIGHT:'#cbd5e1'}"`);
  s+=T(x0,214,'Okná polovica-pokoj / polovica-gesto majú správny štítok, takže ich model neodhadne ako iné gesto (fantóm).','dim sm');
  st.innerHTML=svg(900,230,s);
});

/* ------------------------------------------------ old vs new training windows (6b) */
mkAnim('tc',7,(u,t,st)=>{
  const gap=1.6,ramp=.25,clip=2.6,tot=gap+ramp+clip+ramp+gap,x0=40,W=820,sx=W/tot,WS=.7,step=.15,gs=gap+ramp,ge=gs+clip,a=clamp(u/.85,0,1)*(tot-WS);
  let s=`<rect x="${x0}" y="14" width="${W}" height="22" fill="#232a35"/><rect x="${x0+gs*sx}" y="14" width="${clip*sx}" height="22" fill="${COL.WAVE_RIGHT}" opacity=".8"/>`+T(x0+gs*sx+clip*sx/2,30,'gesto','sm bd','middle','style="fill:#06210f"')+T(x0,10,'prúd REST + klip + REST','dim sm');
  const lane=(y,title,newM)=>{let q=T(x0,y-6,title,'bd sm'),cnt=0,miss=0;
    for(let w=0;w<=tot-WS+1e-9;w+=step){const sh=overlap(w,w+WS,gs,ge)/WS,done=w<=a+1e-9,x=x0+w*sx,inside=sh>.999,restOnly=sh===0,edge=!inside&&!restOnly;
      if(!newM&&!inside&&!restOnly){if(done)miss++;q+=`<rect x="${x}" y="${y}" width="${WS*sx}" height="5" fill="none"/><rect x="${x+WS*sx/2-2}" y="${y}" width="4" height="${done?18:0}" fill="#ef4444" opacity=".85"/>`;continue}
      if(done){cnt++;const col=sh>=.5?COL.WAVE_RIGHT:COL.REST;q+=`<rect x="${x+WS*sx/2-2}" y="${y}" width="4" height="18" fill="${col}"/>`}}
    return [q,cnt,miss]};
  const L1=lane(66,'Stará metóda: okná len vnútri gesta (a čistý REST)',false),L2=lane(126,'Nová metóda: okná cez celý prúd, štítok podľa θ = 0,5',true);
  s+=L1[0]+L2[0]+T(x0,98,'okien: '+L1[1]+' · nikdy nevidené okná cez hranicu (červené): '+L1[2],'sm')+T(x0,158,'okien: '+L2[1]+' · okná cez hranicu majú štítok','sm');
  s+=`<rect x="${x0+a*sx}" y="12" width="${WS*sx}" height="140" fill="none" stroke="#fff" stroke-opacity=".5"/>`;
  s+=T(x0,188,'Červené čiarky = okná, ktoré je z časti pokoj a z časti gesto – staré tréningy ich nemali, a preto na nich model hádal.','dim sm');
  st.innerHTML=svg(900,200,s);
});

/* ------------------------------------------------ HMM engine shared */
const L3=['REST','WAVE_RIGHT','UP'],C3=[COL.REST,COL.WAVE_RIGHT,COL.UP];
const RAWP=[[.85,.1,.05],[.88,.08,.04],[.86,.09,.05],[.84,.1,.06],[.6,.15,.25],[.3,.2,.5],[.3,.25,.45],[.2,.65,.15],[.1,.8,.1],[.08,.84,.08],[.07,.86,.07],[.1,.82,.08],[.25,.6,.15],[.6,.25,.15],[.8,.12,.08],[.85,.1,.05]];
const HP={stay:.95,toR:.25,eps:.01,rst:.93,DT:.15};
const TM=(()=>{const k=3,m=[[HP.rst,(1-HP.rst)/2,(1-HP.rst)/2]];for(let i=1;i<k;i++){const r=Array(k).fill(HP.eps);r[i]=HP.stay;r[0]=HP.toR;const s=r.reduce((a,b)=>a+b,0);m.push(r.map(v=>v/s))}return m})();
function hmmSeq(raw){let b=[1/3,1/3,1/3];return raw.map(p=>{const pr=[0,1,2].map(j=>TM[0][j]*b[0]+TM[1][j]*b[1]+TM[2][j]*b[2]);const nb=pr.map((v,j)=>v*Math.max(p[j],1e-3));const s=nb.reduce((a,c)=>a+c,0);b=nb.map(v=>v/s);return b.slice()})}
function maSeq(raw,n){return raw.map((_,i)=>{const a=raw.slice(Math.max(0,i-n+1),i+1);return [0,1,2].map(k=>a.reduce((s,p)=>s+p[k],0)/a.length)})}
function gateSim(post,minc,stabN,conf){let cur=0,cnt=0,t0=0,stable=0;return post.map((p,i)=>{const now=i*HP.DT;let a=0;for(let k=1;k<3;k++)if(p[k]>p[a])a=k;const c=p[a],eff=c>=minc?a:0;
  if(eff===cur)cnt++;else{cur=eff;cnt=1;t0=now}const el=now-t0;let fire=0;
  if(cnt>=stabN&&el>=conf-1e-9&&eff!==stable){stable=eff;fire=eff>0?eff:-1}
  return {a,c,eff,cnt,el,stable,fire,okC:c>=minc,okN:cnt>=stabN,okT:el>=conf-1e-9}})}
const HB=hmmSeq(RAWP),MA=maSeq(RAWP,5),GN=gateSim(HB,.5,2,.15),GO=gateSim(MA,.65,3,.3);
const argm=p=>{let a=0;for(let k=1;k<p.length;k++)if(p[k]>p[a])a=k;return a};

/* ------------------------------------------------ HMM state graph (7a) */
mkAnim('hg',10,(u,t,st)=>{
  const i=Math.min(RAWP.length-1,Math.floor(u*(RAWP.length-.001))),b=HB[i],pos=[[150,150],[460,70],[460,235]],prev=i?argm(HB[i-1]):0,cur=argm(b);
  let s=`<defs><marker id="hm" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7z" fill="#94a3b8"/></marker></defs>`;
  const edge=(a,c,lab,dx=0,dy=0)=>{const pa=pos[a],pc2=pos[c],hot=(prev===a&&cur===c&&a!==c);const mx=(pa[0]+pc2[0])/2,my=(pa[1]+pc2[1])/2;
    const ang=Math.atan2(pc2[1]-pa[1],pc2[0]-pa[0]),rA=30+b[a]*38,rB=30+b[c]*38,off=7;
    const ox=-Math.sin(ang)*off,oy=Math.cos(ang)*off;
    return `<path d="M${pa[0]+Math.cos(ang)*rA+ox} ${pa[1]+Math.sin(ang)*rA+oy} L${pc2[0]-Math.cos(ang)*(rB+8)+ox} ${pc2[1]-Math.sin(ang)*(rB+8)+oy}" stroke="${hot?'#fbbf24':'#64748b'}" stroke-width="${hot?3.5:1.5}" marker-end="url(#hm)"/>`+T(mx+ox*3+dx,my+oy*3+dy,lab,'sm','middle',`style="fill:${hot?'#fbbf24':'#cbd5e1'}"`)};
  s+=edge(0,1,'REST → gesto (0,035)',-20,-6)+edge(1,0,'gesto → REST 0,25',16,16)+edge(0,2,'REST → gesto (0,035)',-20,24)+edge(2,0,'gesto → REST 0,25',16,-8)+edge(1,2,'gesto → iné 0,01',-62,0)+edge(2,1,'0,01',34,0);
  [[0,'REST','REST drží 0,93'],[1,'WAVE_RIGHT','gesto drží 0,95'],[2,'UP','gesto drží 0,95']].forEach(([k,n,lab])=>{const r=30+b[k]*38;
    s+=`<circle cx="${pos[k][0]}" cy="${pos[k][1]}" r="${r}" fill="${C3[k]}" opacity="${.35+.55*b[k]}" stroke="${k===cur?'#fff':'#334155'}" stroke-width="${k===cur?3:1.5}"/>`+T(pos[k][0],pos[k][1]+4,n,'bd','middle')+(k===0?T(pos[k][0],pos[k][1]+r+16,pc(b[k])+' · '+lab,'sm','middle'):T(pos[k][0]+r+10,pos[k][1]-2,pc(b[k]),'bd sm')+T(pos[k][0]+r+10,pos[k][1]+13,lab,'dim sm'))});
  s+=`<path d="M${pos[0][0]-20} ${pos[0][1]-40} C${pos[0][0]-20} ${pos[0][1]-110} ${pos[0][0]+40} ${pos[0][1]-110} ${pos[0][0]+30} ${pos[0][1]-62}" fill="none" stroke="#64748b" stroke-width="1.3" marker-end="url(#hm)"/>`;
  // right panel: raw model
  s+=T(640,30,'model povedal (surovo), krok '+(i+1)+'/'+RAWP.length,'bd sm');
  RAWP[i].forEach((v,k)=>{s+=T(640,56+k*26,L3[k],'sm')+`<rect x="730" y="${44+k*26}" width="140" height="16" fill="#12171e" stroke="#2a3140"/><rect x="730" y="${44+k*26}" width="${v*140}" height="16" fill="${C3[k]}"/>`+T(876,57+k*26,pc(v),'sm')});
  s+=T(640,150,'HMM presvedčenie','bd sm');
  b.forEach((v,k)=>{s+=T(640,176+k*26,L3[k],'sm')+`<rect x="730" y="${164+k*26}" width="140" height="16" fill="#12171e" stroke="#2a3140"/><rect x="730" y="${164+k*26}" width="${v*140}" height="16" fill="${C3[k]}"/>`+T(876,177+k*26,pc(v),'sm')});
  const rawBad=argm(RAWP[i])===2;s+=T(640,268,rawBad?'Model tu omylom tipuje UP, HMM ho nezobrazí.':'',  'bd sm','start','style="fill:#fca5a5"');
  s+=T(10,300,'Hodnoty na šípkach sú surové váhy z kódu; pred použitím sa riadok normalizuje na súčet 1.','dim sm');
  st.innerHTML=svg(900,312,s);
});

/* ------------------------------------------------ HMM step trial (7b) */
(function(){
  let step=0,timer=null;const out=$('#gl_out'),info=$('#gl_info');
  const bar=(v,c)=>'<span style="display:inline-block;width:'+Math.round(v*60)+'px;height:9px;background:'+c+';border-radius:2px;vertical-align:middle"></span> '+pc(v);
  function draw(){
    let h='<table><tr><th>krok</th><th>model povedal (surovo)</th><th>HMM presvedčenie (REST / WAVE_RIGHT / UP)</th><th>HMM odpoveď</th><th>starý priemer 5</th><th>brána: stav</th><th>robot</th></tr>';
    for(let n=0;n<=step;n++){const raw=RAWP[n],bi=argm(HB[n]),ai=argm(MA[n]),ri=argm(raw),g=GN[n];
      h+='<tr'+(n===step?' style="background:#1b2740"':'')+'><td>'+(n+1)+'</td><td'+(ri===2?' class="neg"':'')+'>'+L3[ri]+' '+pc(raw[ri])+'</td><td>'+HB[n].map((v,j)=>bar(v,C3[j])).join('<br>')+'</td><td>'+L3[bi]+' '+pc(HB[n][bi])+'</td><td'+(ai===2?' class="neg"':'')+'>'+L3[ai]+' '+pc(MA[n][ai])+'</td><td>'+L3[g.stable]+'</td><td>'+(g.fire>0?'🔥 '+L3[g.fire]:g.fire<0?'zastav':'')+'</td></tr>'}
    out.innerHTML=h+'</table>';info.textContent='Krok '+(step+1)+'/'+RAWP.length+(argm(RAWP[step])===2?' – model tu omylom tipuje UP, HMM ho nezobrazí.':'');
  }
  function stop(){if(timer){clearInterval(timer);timer=null;$('#gl_play').textContent='▶ Prehrať'}}
  $('#gl_next').onclick=()=>{stop();if(step<RAWP.length-1)step++;draw()};
  $('#gl_prev').onclick=()=>{stop();if(step>0)step--;draw()};
  $('#gl_rst').onclick=()=>{stop();step=0;draw()};
  $('#gl_play').onclick=function(){if(timer){stop();return}if(step>=RAWP.length-1)step=0;draw();this.textContent='⏸ Pauza';timer=setInterval(()=>{if(step<RAWP.length-1){step++;draw()}else stop()},900)};
  draw();
})();

/* ------------------------------------------------ gate (8) */
mkAnim('gt',11,(u,t,st)=>{
  const i=Math.min(RAWP.length-1,Math.floor(u*(RAWP.length-.001))),x0=140,W=720,dx=W/(RAWP.length-1);
  let s='';
  const lane=(y,title,G,post,thr,N,tm,col)=>{
    let q=`<rect x="${x0}" y="${y}" width="${W+20}" height="64" fill="#12171e" stroke="#2a3140"/>`+T(8,y+16,title,'bd sm')+T(8,y+32,'brána '+thr+' / '+N+' / '+tm,'dim sm');
    q+=`<line x1="${x0}" x2="${x0+W+20}" y1="${y+64-thr*64}" y2="${y+64-thr*64}" stroke="#fbbf24" stroke-dasharray="4 3"/>`+T(x0+W+22,y+64-thr*64+4,'prah '+sk(thr,2),'sm','start','style="fill:#fbbf24"');
    for(let k=1;k<3;k++){let d='';for(let j=0;j<=i;j++)d+=(j?'L':'M')+(x0+j*dx)+' '+(y+64-post[j][k]*64);q+=`<path d="${d}" fill="none" stroke="${C3[k]}" stroke-width="2"/>`}
    for(let j=0;j<=i;j++)if(G[j].fire!==0)q+=`<path d="M${x0+j*dx-7} ${y+64} l7 -13 l7 13z" fill="#fff"/>`;
    const g=G[i];const lamp=(x,ok,lab)=>`<circle cx="${x}" cy="${y+78}" r="7" fill="${ok?'#22c55e':'#7f1d1d'}"/>`+T(x+12,y+82,lab,'sm');
    q+=lamp(x0+30,g.okC,'istota '+pc(g.c)+' ≥ '+sk(thr,2))+lamp(x0+200,g.okN,'po sebe '+g.cnt+' ≥ '+N)+lamp(x0+350,g.okT,'čas '+sk(g.el,2)+' s ≥ '+sk(tm,2));
    q+=T(x0+W+20,y+82,g.stable?'drží: '+L3[g.stable]:'drží: REST','bd sm','end');
    return q};
  s+=lane(16,'NOVÝ reťazec (HMM)',GN,HB,.5,2,.15,'#22c55e');
  s+=lane(124,'STARÝ reťazec (priemer 5)',GO,MA,.65,3,.3,'#ef4444');
  const cx=x0+i*dx;s+=`<line x1="${cx}" x2="${cx}" y1="10" y2="206" stroke="#fff" stroke-opacity=".6"/>`;
  const fN=GN.findIndex(g=>g.fire>0),fO=GO.findIndex(g=>g.fire>0);
  s+=T(8,232,'prvé spustenie akcie: nový krok '+(fN+1)+' ('+sk(fN*HP.DT,2)+' s), starý krok '+(fO<0?'–':(fO+1)+' ('+sk(fO*HP.DT,2)+' s)')+' (ilustratívny pokus)','sm');
  // cooldown / repeat
  const y=250,sx=W/3;s+=T(8,y+16,'držanie gesta','bd sm')+T(8,y+32,'cooldown / opakovanie','dim sm')+`<rect x="${x0}" y="${y}" width="${W}" height="26" fill="#12171e" stroke="#2a3140"/>`;
  const tt=u*3;[[0,.6],[1.2,1.8],[2.4,3]].forEach(([a,b])=>{const w=clamp((tt-a)/(b-a),0,1)*(b-a)*sx;s+=`<rect x="${x0+a*sx}" y="${y}" width="${w}" height="26" fill="#3b2a12" stroke="${COL.nn}"/>`});
  [0,1.2,2.4].forEach(a=>{if(tt>=a)s+=`<path d="M${x0+a*sx-7} ${y+46} l7 -13 l7 13z" fill="#fff"/>`+T(x0+a*sx,y+62,a?'opakovanie':'akcia','sm','middle')});
  s+=T(x0+.3*sx,y+17,'pauza 0,6 s','sm','middle')+T(x0+W,y+44,'0 → 3 s držania gesta: akcia, pauza 0,6 s, ďalšia akcia po 1,2 s','dim sm','end');
  st.innerHTML=svg(900,324,s);
});

/* ------------------------------------------------ decoder lab (9a, 9b) */
const LAB={dt:.15,N:46,g0:1.65,g1:4.65};
const sig=x=>1/(1+Math.exp(-x));
const norm=p=>{const s=p.reduce((a,b)=>a+b,0);return p.map(x=>x/s)};
function synthRaw(scn,old){const L=old?1.0:.7,out=[];
  for(let i=0;i<LAB.N;i++){const t=i*LAB.dt,f=overlap(t-L,t,LAB.g0,LAB.g1)/L,w=.03*Math.sin(i*1.9)+.02*Math.sin(i*4.3);let p;
    if(old){if(f===0)p=[.88,.04,.08];else if(f>=.92)p=[.1,.82,.08];else if(scn==='phantom'&&f<.4)p=[.2,.25,.55];else{const wr=.1+.78*f;p=[Math.max(.04,1-wr-.04),wr,.04]}}
    else{const g=sig((f-.5)*14);p=[1-g-.02,g,.02];if(f===0)p=[.94,.03,.03]}
    out.push(norm(p.map((x,k)=>Math.max(.01,x+(k===1?w:k===0?-w:0)))))}
  return out}
function labModel(scn){const rO=synthRaw(scn,true),rN=synthRaw(scn,false);const pO=maSeq(rO,5),pN=hmmSeq(rN);
  const gs=(post,m,n,c)=>{const G=gateSim(post,m,n,c);return {st:G.map(g=>g.stable),fire:G.map(g=>g.fire)}};
  return {rawO:rO,rawN:rN,pO,pN,gO:gs(pO,.65,3,.3),gN:gs(pN,.5,2,.15)}}
function chainPanel(y0,title,raw,post,gate,i1,tag){
  const x0=70,W=800,H=96,dx=W/(LAB.N-1);let s=`<rect x="${x0}" y="${y0}" width="${W}" height="${H}" fill="#12171e" stroke="#2a3140"/>`+T(8,y0+14,title,'bd sm')+T(8,y0+30,tag,'dim sm');
  [.25,.5,.75].forEach(f=>{s+=`<line x1="${x0}" x2="${x0+W}" y1="${y0+H-f*H}" y2="${y0+H-f*H}" stroke="#222a36"/>`});
  const ln=(arr,k,c,w,o)=>{let d='';for(let i=0;i<=i1;i++)d+=(i?'L':'M')+(x0+i*dx).toFixed(1)+' '+(y0+H-arr[i][k]*H).toFixed(1);return `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" opacity="${o}"/>`};
  s+=ln(raw,1,C3[1],1,.35)+ln(raw,2,C3[2],1,.35)+ln(post,1,C3[1],2.6,1)+ln(post,2,C3[2],2.6,1);
  const ly=y0+H+4;
  for(let i=0;i<=i1;i++){const a=argm(post[i]);s+=`<rect x="${x0+i*dx-dx/2}" y="${ly}" width="${dx}" height="9" fill="${C3[a]}"/><rect x="${x0+i*dx-dx/2}" y="${ly+11}" width="${dx}" height="9" fill="${C3[gate.st[i]]}"/>`;if(gate.fire[i]>0)s+=`<path d="M${x0+i*dx-6} ${ly+34} l6 -11 l6 11z" fill="#fff"/>`}
  return s+T(6,ly+8,'zobraz.','dim sm')+T(6,ly+19,'brána','dim sm')}
function mkLab(id,scn){
  const m=labModel(scn);
  const lat=g=>{const i=g.fire.findIndex(f=>f===1);return i<0?null:i*LAB.dt-LAB.g0},ph=p=>p.reduce((s,q)=>s+(argm(q)===2?LAB.dt:0),0);
  const lo=lat(m.gO),ln=lat(m.gN),po=ph(m.pO),pn=ph(m.pN);
  const sm=document.createElement('div');sm.className='note';sm.id=id+'_r';document.getElementById(id).appendChild(sm);
  mkAnim(id,6.9,(u,t,st)=>{
    const i1=Math.min(LAB.N-1,Math.floor(t/LAB.dt)),x0=70,W=800,gx=LAB.g0/(LAB.dt*(LAB.N-1))*W,gw=(LAB.g1-LAB.g0)/(LAB.dt*(LAB.N-1))*W;
    let s=T(8,22,'pravda','bd sm')+`<rect x="${x0}" y="10" width="${W}" height="16" fill="#12171e" stroke="#2a3140"/><rect x="${x0+gx}" y="10" width="${gw}" height="16" fill="${C3[1]}" opacity=".85"/>`+T(x0+gx+6,22,'WAVE_RIGHT drží gesto','sm bd','start','style="fill:#06210f"');
    s+=chainPanel(40,'PRED (V1/V2)',m.rawO,m.pO,m.gO,i1,'okno 1,0 s, priemer 5, brána 0,65/3/0,3 s')+chainPanel(196,'PO (V3+)',m.rawN,m.pN,m.gN,i1,'okno 0,7 s, HMM, brána 0,5/2/0,15 s');
    const cx=x0+i1*W/(LAB.N-1);s+=`<line x1="${cx}" x2="${cx}" y1="34" y2="350" stroke="#fff" stroke-opacity=".6"/>`;
    s+=`<rect x="${x0}" y="358" width="9" height="9" fill="${C3[1]}"/>`+T(x0+14,366,'WAVE_RIGHT (tenká = surová, hrubá = po dekodéri)','dim sm')+`<rect x="${x0+400}" y="358" width="9" height="9" fill="${C3[2]}"/>`+T(x0+414,366,'UP (fantóm)','dim sm')+`<rect x="${x0+500}" y="358" width="9" height="9" fill="${C3[0]}"/>`+T(x0+514,366,'REST   ▲ = brána spustí akciu','dim sm');
    st.innerHTML=svg(900,376,s);
    sm.innerHTML=`Ilustračná odozva: <b>pred</b> ${lo==null?'–':sk(lo,2)+' s'} do akcie, zlé gesto zobrazené ${sk(po,2)} s · <b>po</b> ${ln==null?'–':sk(ln,2)+' s'} do akcie, zlé gesto zobrazené ${sk(pn,2)} s (syntetický príklad, nie merané čísla).`;
  });
}
mkLab('c1','latency');mkLab('c2','phantom');

/* ------------------------------------------------ cutter (10a) */
(function(){
  const c=D.cut,CC=c.C,e=c.e,tt=c.t,n=e.length,hi=c.hi,lo=c.lo;
  $('#cutdur').textContent=sk(c.dur_full,0);$('#cutn').textContent=c.n_spans_full;
  let on=false,start=0;const raw=[];
  for(let i=0;i<n;i++){if(!on&&e[i]>=hi){on=true;start=i}else if(on&&e[i]<lo){on=false;raw.push([start,i])}}
  if(on)raw.push([start,n]);
  const merged=[];raw.forEach(([a,b])=>{if(merged.length&&tt[a]-tt[merged[merged.length-1][1]-1]<CC.MERGE)merged[merged.length-1][1]=b;else merged.push([a,b])});
  const fin=merged.filter(([a,b])=>{const d=tt[b-1]-tt[a];return d>=CC.MIN&&d<=CC.MAX});
  const rest=c.rest,top=Math.max(...e)*1.05;
  mkAnim('cu',14,(u,t,st)=>{
    const x0=50,W=830,y0=20,H=170,TX=tt[n-1],X=ti=>x0+ti/TX*W,Y=v=>y0+H-v/top*H;
    const phase=u<.78?0:(u<.89?1:2),scan=phase===0?u/.78:1,ci=Math.floor(scan*(n-1));
    let s=`<rect x="${x0}" y="${y0}" width="${W}" height="${H}" fill="#12171e" stroke="#2a3140"/>`;
    s+=`<line x1="${x0}" x2="${x0+W}" y1="${Y(hi)}" y2="${Y(hi)}" stroke="#22c55e" stroke-dasharray="5 4"/>`+T(x0+W-4,Y(hi)-4,'HI = '+CC.HI+' (štart)','sm','end','style="fill:#4ade80"')+`<line x1="${x0}" x2="${x0+W}" y1="${Y(lo)}" y2="${Y(lo)}" stroke="#f59e0b" stroke-dasharray="5 4"/>`+T(x0+W-4,Y(lo)+13,'LO = '+CC.LO+' (zostáva)','sm','end','style="fill:#fbbf24"')+`<line x1="${x0}" x2="${x0+W}" y1="${Y(rest)}" y2="${Y(rest)}" stroke="#475569"/>`+T(x0+4,Y(rest)-4,'pokoj (15. perc.)','dim sm');
    let cs=false,cst=0;
    for(let i=0;i<=ci;i++){if(!cs&&e[i]>=hi){cs=true;cst=i}else if(cs&&e[i]<lo){cs=false;if(phase===0)s+=`<rect x="${X(tt[cst])}" y="${y0}" width="${X(tt[i])-X(tt[cst])}" height="${H}" fill="#ef4444" opacity=".22"/>`}}
    if(cs&&phase===0)s+=`<rect x="${X(tt[cst])}" y="${y0}" width="${X(tt[ci])-X(tt[cst])}" height="${H}" fill="#22c55e" opacity=".3"/>`;
    let d='';for(let i=0;i<=ci;i++)d+=(i?'L':'M')+X(tt[i]).toFixed(1)+' '+Y(e[i]).toFixed(1);
    s+=`<path d="${d}" fill="none" stroke="#60a5fa" stroke-width="1.5"/>`;
    if(phase===0)s+=`<line x1="${X(tt[ci])}" x2="${X(tt[ci])}" y1="${y0}" y2="${y0+H}" stroke="#fff"/>`;
    if(phase>=1)merged.forEach(([a,b])=>{const d2=tt[b-1]-tt[a],ok=d2>=CC.MIN&&d2<=CC.MAX;s+=`<rect x="${X(tt[a])}" y="${y0}" width="${X(tt[b-1])-X(tt[a])}" height="${H}" fill="${ok?'#ef4444':'#64748b'}" opacity="${ok?.3:.25}"/>`+(ok?'':T(X(tt[a]),y0+12,'✕','sm'))});
    if(phase>=2)fin.forEach(([a,b])=>{const pa=tt[a]-CC.PAD,pb=tt[b-1]+CC.PAD;s+=`<rect x="${X(Math.max(0,pa))}" y="${y0+H+8}" width="${X(pb)-X(Math.max(0,pa))}" height="14" fill="#3b82f6" opacity=".75" rx="3"/><rect x="${X(tt[a])}" y="${y0+H+8}" width="${X(tt[b-1])-X(tt[a])}" height="14" fill="#22c55e" rx="3"/>`});
    for(let ti=0;ti<=40;ti+=5)s+=T(X(ti),y0+H+(phase>=2?38:16),ti+' s','dim sm','middle');
    const msg=phase===0?`① skenovanie obálky: štart keď obálka ≥ HI, koniec keď klesne pod LO – nájdených zatiaľ ${raw.filter(r=>r[1]<=ci).length} úsekov`:phase===1?`② zlievanie úsekov s medzerou &lt; ${sk(CC.MERGE,1)} s a vyradenie krátkych (&lt; ${sk(CC.MIN,1)} s) a dlhých (&gt; ${sk(CC.MAX,0)} s) – šedé sú vyradené`:`③ každý úsek dostane ±${sk(CC.PAD,1)} s skutočného pokoja (modrá = klip, zelená = označené gesto): ${fin.length} klipov v prvých 40 s`;
    s+=T(x0,y0+H+(phase>=2?62:42),msg,'bd sm')+T(x0,y0+H+(phase>=2?80:60),'modrá čiara = kalibrovaná priemerná úroveň cez 8 kanálov, vyhladená 0,2 s (reálne dáta)','dim sm');
    st.innerHTML=svg(900,y0+H+92,s);
  });
})();

/* ------------------------------------------------ counts (10b) */
mkAnim('cn',3.5,(u,t,st)=>{
  const B={UP:39,DOWN:39,WAVE_RIGHT:8,FIST:7,OPEN:7,THUMB_UP:8,WAVE_LEFT:8,REST:6},A={UP:39,DOWN:39,WAVE_RIGHT:30,FIST:24,OPEN:23,THUMB_UP:23,WAVE_LEFT:8,REST:6},order=Object.keys(B),f=ease(clamp((u-.15)/.6,0,1));
  let s='';order.forEach((g,i)=>{const v=lerp(B[g],A[g],f),y=14+i*30;s+=T(8,y+15,g,'sm bd')+`<rect x="130" y="${y}" width="${v/39*600}" height="20" rx="3" fill="${COL[g]}"/>`+T(130+v/39*600+8,y+15,Math.round(v)+(A[g]!==B[g]&&f>.99?'  (bolo '+B[g]+')':''),'sm')});
  s+=T(130,262,f<.5?'PRED: UP a DOWN dominujú (po 39), ostatné 6–8':'PO: voľné nahrávky rozrezané → WAVE_RIGHT 30, FIST 24, OPEN 23, THUMB_UP 23','bd sm');
  st.innerHTML=svg(900,274,s);
});

/* ------------------------------------------------ morph (11) */
(function(){
  const pairs=[['WAVE_RIGHT','UP'],['OPEN','DOWN']];let pi=0;
  const A=mkAnim('mo',6,(u,t,st)=>{
    const [a,b]=pairs[pi],ma=C.med[a],mb=C.med[b],na=Math.max(...ma),nb=Math.max(...mb),f=u<.5?ease(u/.5):1-ease((u-.5)/.5);
    let s='';ma.forEach((v,i)=>{const x=60+i*100,va=v/na,vb=mb[i]/nb,h=lerp(va,vb,f)*170;s+=`<rect x="${x}" y="${200-h}" width="60" height="${h}" fill="${f<.5?COL[a]:COL[b]}" opacity=".9"/><rect x="${x-3}" y="${200-va*170}" width="3" height="${va*170}" fill="${COL[a]}"/><rect x="${x+60}" y="${200-vb*170}" width="3" height="${vb*170}" fill="${COL[b]}"/>`+T(x+30,218,'CH'+(i+1),'dim sm','middle')});
    s+=T(10,16,'profil: '+a+' ⇄ '+b,'bd')+`<rect x="10" y="24" width="10" height="10" fill="${COL[a]}"/>`+T(24,33,a,'sm')+`<rect x="130" y="24" width="10" height="10" fill="${COL[b]}"/>`+T(144,33,b,'sm');
    s+=T(450,240,'kosínusová podobnosť profilov podľa zadania: '+(pi?'0,785':'0,974'),'bd sm','middle');
    st.innerHTML=svg(900,254,s);
  });
  $$('#mo .ctl button').forEach(b=>b.onclick=()=>{$$('#mo .ctl button').forEach(x=>x.classList.remove('on'));b.classList.add('on');pi=+b.dataset.p;A.draw()});
})();

/* ------------------------------------------------ window fix (12) */
(function(){
  const env=t=>Math.exp(-Math.pow((t-1.0)/.12,2))+.04;
  const A=mkAnim('wf',7,(u,t,st)=>{
    const Lv=+$('#wf_r').value/100,te=.35+u*1.5,x0=70,W=760;$('#wf_v').textContent=sk(Lv,2)+' s  →  natiahnutie '+sk(1/Lv,2)+'×';
    let s='';
    const row=(y,Lw,S,col,title,sub,wpx)=>{
      s+=T(x0,y-8,title,'bd sm')+T(x0+W,y-8,sub,'dim sm','end')+`<rect x="${x0}" y="${y}" width="${wpx}" height="70" fill="#12171e" stroke="#2a3140"/>`;
      let d='';for(let k=0;k<S;k++){const tk=te-Lw+(k+.5)*Lw/S,v=env(tk),x=x0+(k+.5)/S*wpx,h=clamp(v,0,1)*60;s+=`<rect x="${x-wpx/S/2+.5}" y="${y+66-h}" width="${Math.max(1,wpx/S-1)}" height="${h}" fill="${col}" opacity=".9"/>`}
      s+=T(x0,y+88,S+' vzoriek · '+sk(Lw/S*1000,1)+' ms na vzorku','dim sm')};
    row(30,1.0,60,COL.nn,'TRÉNING V3/V4: okno 1,0 s → 60 vzoriek','okno 1,0 s',W);
    row(150,Lv,60,COL.nn,'ŽIVO V3/V4: okno '+sk(Lv,2)+' s natiahnuté na 60 vzoriek','okno '+sk(Lv,2)+' s → ×'+sk(1/Lv,2),W);
    row(270,.7,42,COL.nn,'V4W (TRÉNING aj ŽIVO): okno 0,7 s → 42 vzoriek','okno 0,7 s',W*.7);
    s+=T(x0,376,'Zášvih má v riadku 1 aj 3 rovnaký počet vzoriek; v riadku 2 je rozťahnutý, takže pre sieť „trvá“ '+sk(1/Lv,2)+'× dlhšie.','sm');
    st.innerHTML=svg(900,392,s);
  });
  $('#wf_r').oninput=()=>A.draw();
})();

/* ------------------------------------------------ resample (13a) */
mkAnim('rs',7,(u,t,st)=>{
  const x0=50,W=800,H=110,y0=30,dur=.5,X=ti=>x0+ti/dur*W,Y=v=>y0+H-v*H;
  const f=ti=>.5+.4*Math.sin(ti*22)*Math.exp(-ti*2)+.25*Math.sin(ti*9);
  const ts=[];let a=0,seed=3;while(a<dur){ts.push(a);seed=(seed*16807)%2147483647;const r=seed/2147483647;a+=r<.35?.007:.0275}
  const grid=[];for(let k=0;k*(1/60)<dur;k++)grid.push(k/60);
  const cur=u*dur,interp=tg=>{let i=0;while(i<ts.length-2&&ts[i+1]<tg)i++;const a2=ts[i],b2=ts[i+1],w=(tg-a2)/(b2-a2);return lerp(f(a2),f(b2),clamp(w,0,1))};
  let s=`<rect x="${x0}" y="${y0}" width="${W}" height="${H}" fill="#12171e" stroke="#2a3140"/>`;
  let d='';ts.forEach((tk,i)=>{if(tk<=cur)d+=(d?'L':'M')+X(tk)+' '+Y(f(tk))});s+=`<path d="${d}" fill="none" stroke="#64748b" stroke-width="1"/>`;
  ts.forEach(tk=>{if(tk<=cur)s+=`<circle cx="${X(tk)}" cy="${Y(f(tk))}" r="3.5" fill="#94a3b8"/>`});
  grid.forEach(tg=>{if(tg<=cur&&tg<=ts[ts.length-2])s+=`<line x1="${X(tg)}" x2="${X(tg)}" y1="${y0+H}" y2="${y0+H+10}" stroke="${COL.nn}"/><circle cx="${X(tg)}" cy="${Y(interp(tg))}" r="3.5" fill="${COL.nn}"/><line x1="${X(tg)}" x2="${X(tg)}" y1="${Y(interp(tg))}" y2="${y0+H}" stroke="${COL.nn}" stroke-opacity=".25"/>`});
  s+=`<line x1="${X(cur)}" x2="${X(cur)}" y1="${y0}" y2="${y0+H}" stroke="#fff"/>`;
  s+=`<circle cx="${x0}" cy="${y0+H+34}" r="4" fill="#94a3b8"/>`+T(x0+10,y0+H+38,'vzorky pásky (~50 Hz, nerovnomerné, v dávkach)','sm')+`<circle cx="${x0+360}" cy="${y0+H+34}" r="4" fill="${COL.nn}"/>`+T(x0+370,y0+H+38,'mriežka 60 Hz (lineárna interpolácia) – to dostane model','sm');
  s+=T(x0,y0+H+60,'čas → (0,5 s)','dim sm');
  st.innerHTML=svg(900,y0+H+72,s);
});

/* ------------------------------------------------ live path (13b) */
(function(){
  let dec='hmm';
  const A=mkAnim('lp',12,(u,t,st)=>{
    const bw=190,bh=70;
    const N=[
     ['Páska (Myo)','~50 Hz, 8 kanálov','akvizičné vlákno → ring buffer',15,24,'#334155'],
     ['Rolling okno','posledných 0,7 s','každých 150 ms (controller.tick)',245,24,'#334155'],
     ['Resample 60 Hz','pravidelná mriežka','42 vzoriek (V4W) / 60 (V3, V4)',475,24,'#334155'],
     ['Kalibrácia','affine, škála 600','pokoj + referencia osoby',705,24,'#334155'],
     ['GRU (NN)','pozornosť + softmax','8 pravdepodobností',15,200,COL.nn],
     ['DEKODÉR','','',245,170,'#60a5fa'],
     ['Brána','istota ≥ 0,5 · 2× · 0,15 s','cooldown 0,6 s',475,200,'#334155'],
     ['Robot','krok ramena','simulácia vždy, robot ak je pripojený',705,200,'#34d399']];
    const path=[[110,59],[340,59],[570,59],[800,59],[800,130],[110,130],[110,235],[340,235],[570,235],[800,235]];
    // path points mapping per stage: 0..7 nodes
    const stop=[[110,59],[340,59],[570,59],[800,59],[110,235],[340,205],[570,235],[800,235]];
    const act=Math.min(7,Math.floor(u*8)),fr=u*8-act;
    let s=`<defs><marker id="lpa" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6z" fill="#64748b"/></marker></defs>`;
    [[205,59,245,59],[435,59,475,59],[665,59,705,59],[300,235,0,0]].slice(0,3).forEach(l=>s+=`<path d="M${l[0]} ${l[1]} L${l[2]} ${l[3]}" stroke="#64748b" stroke-width="1.6" marker-end="url(#lpa)"/>`);
    s+=`<path d="M800 94 L800 135 L110 135 L110 200" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#lpa)"/><path d="M205 235 L245 235" stroke="#64748b" stroke-width="1.6" marker-end="url(#lpa)"/><path d="M435 235 L475 235" stroke="#64748b" stroke-width="1.6" marker-end="url(#lpa)"/><path d="M665 235 L705 235" stroke="#64748b" stroke-width="1.6" marker-end="url(#lpa)"/>`;
    N.forEach((n,i)=>{if(i===5)return;const on=i===act;s+=`<rect x="${n[3]}" y="${n[4]}" width="${bw}" height="${bh}" rx="9" fill="${on?'#1f3a66':'#1a2230'}" stroke="${on?n[5]==='#334155'?'#60a5fa':n[5]:(i<act?'#22c55e':n[5])}" stroke-width="${on?3:1.6}"/>`+T(n[3]+10,n[4]+22,n[0],'bd')+T(n[3]+10,n[4]+40,n[1],'sm')+T(n[3]+10,n[4]+57,n[2],'dim sm','start','style="font-size:10px"')});
    // decoder fork
    const dx=245,on5=act===5;
    s+=`<rect x="${dx-6}" y="${160}" width="${bw+12}" height="${150}" rx="10" fill="none" stroke="${on5?'#60a5fa':'#334155'}" stroke-dasharray="5 4"/>`+T(dx+bw/2,176,'DEKODÉR (tlačidlo v aplikácii)','bd sm','middle');
    [['hmm','HMM StickyDecoder','presvedčenie cez viac okien',186],['legacy','LEGACY','kĺzavý priemer 5 (~0,75 s oneskorenie)',250]].forEach(([k,a,b,y])=>{const sel=dec===k;s+=`<rect x="${dx}" y="${y}" width="${bw}" height="52" rx="8" fill="${sel?(on5?'#1f3a66':'#16301f'):'#141a24'}" stroke="${sel?'#22c55e':'#334155'}" stroke-width="${sel?2.5:1}" opacity="${sel?1:.55}"/>`+T(dx+10,y+21,(sel?'● ':'○ ')+a,'bd sm')+T(dx+10,y+40,b,'dim sm','start','style="font-size:10px"')});
    s+=`<path d="M205 235 L${dx} ${dec==='hmm'?212:276}" stroke="#64748b" stroke-width="1.4" fill="none"/>`;
    s+=`<path d="M${dx+bw} ${dec==='hmm'?212:276} L475 235" stroke="#64748b" stroke-width="1.4" fill="none"/>`;
    const caps=['Páska posiela EMG ~50 Hz do ring bufferu; sériový port používa len akvizičné vlákno.','Každých 150 ms sa vezme posledných 0,7 s signálu.','Okno sa preškáluje na pravidelnú mriežku 60 Hz (42 vzoriek pre V4W).','Kalibrácia osoby: odpočet pokoja a delenie referenciou (affine).','GRU spracuje okno a vráti surové pravdepodobnosti 8 gest.',dec==='hmm'?'HMM zhromažďuje dôkaz cez okná; jedno zlé okno ho nezvráti.':'LEGACY: priemer posledných 5 odpovedí – jednoduchý, ale pomalší (~0,75 s).','Brána: istota, počet po sebe a čas; potom akcia a cooldown.','Robot vykoná krok (v režime TARGET auto sa simulácia hýba vždy).'];
    const dest=stop.map(p=>p);let a=dest[act],b=dest[Math.min(7,act+1)];
    s+=`<circle cx="${lerp(a[0],b[0],fr)}" cy="${lerp(a[1],b[1],fr)}" r="7" fill="#fbbf24"/>`;
    const cap='▶ '+caps[act];s+=T(15,326,cap.length>135?cap.slice(0,cap.lastIndexOf(' ',135)):cap,'sm','start','style="fill:#fbbf24"')+(cap.length>135?T(15,342,cap.slice(cap.lastIndexOf(' ',135)).trim(),'sm','start','style="fill:#fbbf24"'):'');
    st.innerHTML=svg(900,352,s);
  });
  $$('#lp .ctl button').forEach(b=>b.onclick=()=>{$$('#lp .ctl button').forEach(x=>x.classList.remove('on'));b.classList.add('on');dec=b.dataset.d;A.draw()});
})();

/* ------------------------------------------------ evidence (14) */
mkAnim('ev',5,(u,t,st)=>{
  const f=ease(clamp((u-.1)/.6,0,1));let s='';
  const G=[['Latencia (s)',1.58,.89,1.8,2,'simulácia','#06b6d4'],['Zlé gesto zobrazené (s/gesto)',.26,.01,.3,2,'simulácia','#06b6d4'],['Zásah (%)',83,94,100,0,'simulácia','#06b6d4'],['Kalibrácia V1 → V2 (%, k = 3)',75.9,83.4,100,1,'benchmark','#a855f7']];
  G.forEach((g,i)=>{const y=14+i*62,fm=v=>sk(v,g[4]);
    s+=T(8,y+12,g[0],'bd sm')+`<rect x="300" y="${y-2}" width="76" height="17" rx="8" fill="${g[6]}" opacity=".35"/>`+T(338,y+11,g[5],'sm','middle')
      +`<rect x="8" y="${y+20}" width="${g[1]/g[3]*400*f}" height="14" fill="#ef4444" opacity=".85"/>`+T(14+g[1]/g[3]*400*f,y+31,'pred '+fm(g[1]),'sm')
      +`<rect x="8" y="${y+38}" width="${g[2]/g[3]*400*f}" height="14" fill="#22c55e"/>`+T(14+g[2]/g[3]*400*f,y+49,'po '+fm(g[2]),'sm')});
  // pure GRU per person
  const px=560,pr=[['Barbora',39],['Betka',84],['Bruno',69],['Dano',76],['Miso',70]];
  s+=T(px,26,'Čisté GRU (zoo CV): presnosť okien po osobách (%)','bd sm')+`<rect x="${px}" y="34" width="68" height="17" rx="8" fill="#f59e0b" opacity=".35"/>`+T(px+34,47,'zoo CV','sm','middle');
  pr.forEach(([n,v],i)=>{const y=62+i*28;s+=T(px,y+14,n,'sm')+`<rect x="${px+62}" y="${y}" width="200" height="18" fill="#12171e" stroke="#2a3140"/><rect x="${px+62}" y="${y}" width="${v/100*200*f}" height="18" fill="${COL.nn}"/>`+T(px+268,y+14,f>.95?v+' %':'','sm')});
  s+=`<line x1="${px+62+.677*200}" x2="${px+62+.677*200}" y1="58" y2="206" stroke="#fff" stroke-dasharray="4 3"/>`+T(px+62+.677*200,208,'priemer 67,7 % (±15)','sm','middle');
  // unmeasured
  const uy=290;s+=T(8,uy-6,'Nezmerané (čiarkovaný prázdny rámik = žiadne číslo):','bd sm');
  [['V4: menej zámen UP/WAVE_RIGHT a OPEN/DOWN?'],['V4W: vplyv opravy okna na presnosť?'],['živý test na hardvéri (žiadna verzia)']].forEach((r,i)=>{const x=8+i*296;s+=`<rect x="${x}" y="${uy+4}" width="282" height="46" rx="8" fill="none" stroke="#7b8798" stroke-dasharray="6 4" opacity="${.4+.6*f}"/>`+T(x+141,uy+24,r[0],'sm','middle')+T(x+141,uy+40,'nezmerané','dim sm','middle')});
  st.innerHTML=svg(900,352,s);
});
