(function(){
  const H=window.__pathDebug.cylHitsTri, o=[0,0,0], n=[0,1,0], e1=[1,0,0], e2=[0,0,-1], r=0.525;
  const T=(a,b,c)=>new Float32Array([...a,...b,...c]);
  const t=(name,P,h0,h1,exp)=>{ const g=H(o,n,e1,e2,h0,h1,r,P,0,3,6); return name+':'+(g===exp?'ok':'FAIL(got '+g+')'); };
  const res=[];
  res.push(t('cap through axis @h=1, slab .1-2', T([-1,1,-1],[1,1,-1],[0,1,2]), 0.1,2, true));
  res.push(t('cap @h=1, slab 1.5-3',             T([-1,1,-1],[1,1,-1],[0,1,2]), 1.5,3, false));
  res.push(t('wall at 0.4, h 0..5',              T([0.4,0,-3],[0.4,0,3],[0.4,5,0]), 0.1,12, true));
  res.push(t('wall at 0.6, h 0..5',              T([0.6,0,-3],[0.6,0,3],[0.6,5,0]), 0.1,12, false));
  res.push(t('wall at 0.4 but below slab',       T([0.4,-3,-3],[0.4,-3,3],[0.4,0.05,0]), 0.1,12, false));
  res.push(t('far tri',                          T([5,1,5],[6,1,5],[5,1,6]), 0.1,12, false));
  res.push(t('tilted plane crossing axis',       T([-2,0.5,-2],[2,3,-2],[0,2,3]), 0.1,12, true));
  res.push(t('edge grazing at 0.52',             T([0.52,1,-1],[0.52,1,1],[3,1,0]), 0.1,12, true));
  res.push(t('edge at 0.53',                     T([0.53,1,-1],[0.53,1,1],[3,1,0]), 0.1,12, false));
  res.push(t('wall in axis plane, beside (x 1..2)', T([1,0,0],[2,0,0],[1.5,5,0]), 0.1,12, false));
  res.push(t('wall in axis plane through axis',  T([-1,0,0],[1,0,0],[0,5,0]), 0.1,12, true));
  return res.join(' | ');
})()
