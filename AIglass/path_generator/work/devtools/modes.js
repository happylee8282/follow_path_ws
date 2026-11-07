(async function(){
  const D=window.__pathDebug, out=[];
  const wait=()=>new Promise(r=>{ const t=setInterval(()=>{ if(!D.BUSY()){ clearInterval(t); r(); } },100); });
  for(const m of ['center','medial','inset','fill','serp','auto']){
    const s=document.querySelector('#pmode'); s.value=m; s.onchange();
    if(m==='fill'||m==='serp'){ document.querySelector('#papply').click(); }
    D.run(); await new Promise(r=>setTimeout(r,200)); await wait();
    const L=D.LAST(); const st=document.querySelector('#pstat').innerText;
    const err = /실패|못했습니다|Error|undefined|NaN/.test(st) ? ' !! '+st.replace(/\s+/g,' ').slice(0,160) : '';
    out.push(m+': '+(L? ('chains '+L.res.stats.nChains+' len '+L.res.stats.total.toFixed(0)+' cov '+(L.res.stats.cov*100).toFixed(0)+'% turns '+L.res.stats.nTurns+' needleHit '+(L.res.needle?L.res.needle.nHit:'-')+' how '+L.res.stats.hows) : 'no result')+err);
  }
  // 내보내기 함수가 예외 없이 도는지 (다운로드는 헤드리스에서 무시됨)
  for(const b of ['#pcsv','#pjson','#pnc','#bExpJson']){ try{ document.querySelector(b).click(); out.push(b+' ok'); }catch(e){ out.push(b+' EXC '+e.message); } }
  document.querySelector('#preset').click(); out.push('reset ok speed='+document.querySelector('#pspeed').value+' bead='+document.querySelector('#pbead').value);
  return out.join('\n');
})()
