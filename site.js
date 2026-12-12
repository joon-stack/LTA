// LTA public page v1 (dark only): nav progress, hero reel, statements, example gallery with one clock, motion x scene grid,
// keyboard player, BibTeX copy. Videos load only near the screen and pause when off screen.
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const root = document.documentElement;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const load = v => { if (!v.getAttribute('src') && v.dataset.src) { v.preload = 'auto'; v.src = v.dataset.src; } };
  const play = v => { load(v); const p = v.play(); if (p) p.catch(() => {}); };

  // nav progress and active link
  const bar = $('#progress');
  const links = $$('.nav-links a').map(a => [a, document.getElementById(a.getAttribute('href').slice(1))]).filter(x => x[1]);
  const onScroll = () => {
    const h = document.documentElement.scrollHeight - innerHeight;
    bar.style.width = (h > 0 ? 100 * scrollY / h : 0) + '%';
    let cur = null;
    links.forEach(([a, sec]) => { if (sec.getBoundingClientRect().top < innerHeight * 0.4) cur = a; });
    links.forEach(([a]) => a.classList.toggle('on', a === cur));
  };
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // statements: words light up as the line crosses the middle of the screen
  const statements = $$('[data-words]').map(p => {
    const walk = node => [...node.childNodes].forEach(c => {
      if (c.nodeType === 3) {
        const frag = document.createDocumentFragment();
        c.textContent.split(/(\s+)/).forEach(t => {
          if (!t) return;
          if (/^\s+$/.test(t)) frag.append(t);
          else { const s = document.createElement('span'); s.className = 'w'; s.textContent = t; frag.append(s); }
        });
        c.replaceWith(frag);
      } else if (c.nodeType === 1 && !c.classList.contains('draft')) walk(c);
    });
    walk(p);
    return { p, words: $$('.w', p) };
  });
  const lightWords = () => statements.forEach(({ p, words }) => {
    if (reduce) { words.forEach(w => w.classList.add('lit')); return; }
    const r = p.getBoundingClientRect();
    const t = Math.min(1, Math.max(0, (innerHeight * 0.85 - r.top) / (r.height + innerHeight * 0.35)));
    const n = Math.round(t * words.length);
    words.forEach((w, i) => w.classList.toggle('lit', i < n));
  });
  addEventListener('scroll', lightWords, { passive: true });
  lightWords();

  // hero: the montage behind the knockout word plays while on screen (held on its poster with reduced motion)
  const hm = $('#hero-montage');
  if (hm && !reduce) new IntersectionObserver(es => {
    if (es[0].isIntersecting) { const q = hm.play(); if (q) q.catch(() => {}); } else hm.pause();
  }).observe(hm);

  // teaser: starts muted when half on screen, pauses when it leaves; a pause by the viewer is kept
  const tv = $('#teaser-video');
  let tvUserPaused = false, tvAuto = false;
  tv.addEventListener('pause', () => { if (!tvAuto) tvUserPaused = true; tvAuto = false; });
  tv.addEventListener('play', () => { tvUserPaused = false; });
  if (!reduce) new IntersectionObserver(es => {
    if (es[0].isIntersecting) { if (!tvUserPaused && tv.paused) { const q = tv.play(); if (q) q.catch(() => {}); } }
    else if (!tv.paused) { tvAuto = true; tv.pause(); }
  }, { threshold: 0.35 }).observe(tv);

  // a clock shared by the videos (or sprites) of one view: Play/Pause, a seek bar, a frame readout
  function makeClock(el, frames, onSeek, onPlay) {
    const btn = $('[data-play]', el), scrub = $('[data-scrub]', el), fno = $('[data-fno]', el);
    const c = { playing: !reduce, frames };
    c.show = p => { scrub.value = Math.round(p * 1000); fno.textContent = `frame ${Math.max(1, Math.round(p * c.frames))} / ${c.frames}`; };
    c.set = on => { c.playing = on; btn.textContent = on ? 'Pause' : 'Play'; btn.setAttribute('aria-pressed', String(!on)); onPlay(on); };
    btn.addEventListener('click', () => c.set(!c.playing));
    scrub.addEventListener('input', () => { if (c.playing) c.set(false); const p = scrub.value / 1000; onSeek(p); c.show(p); });
    return c;
  }

  // card sections (handheld, moving content): paddles, lazy videos, one clock per section (12-02: was one tabbed gallery)
  $$('.gallery-sec').forEach(gallery => {
    const tracks = $$('.track', gallery);
    const activeTrack = () => tracks.find(t => !t.hidden);
    const galVids = () => $$('video', activeTrack());
    let galClock = null;
    const galIO = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target; v.dataset.vis = e.isIntersecting ? '1' : '';
      if (e.isIntersecting) { load(v); if (galClock && galClock.playing && !v.closest('[hidden]')) play(v); } else v.pause();
    }), { rootMargin: '200px 400px' });
    $$('video', gallery).forEach(v => galIO.observe(v));
    galClock = makeClock($('[data-clock]', gallery), Number(activeTrack().dataset.frames),
      p => galVids().forEach(v => { load(v); v.pause(); if (v.duration) v.currentTime = p * v.duration; }),
      on => galVids().forEach(v => { if (!on) v.pause(); else if (v.dataset.vis === '1') play(v); }));
    const galTick = () => {
      const v = galVids().find(w => w.dataset.vis === '1' && w.duration);
      if (galClock.playing && v) galClock.show(v.currentTime / v.duration);
      requestAnimationFrame(galTick);
    };
    requestAnimationFrame(galTick);
    $$('.paddles .ctl', gallery).forEach(b => b.addEventListener('click', () => {
      const tr = activeTrack(), card = $('.card', tr);
      tr.scrollBy({ left: Number(b.dataset.dir) * ((card ? card.offsetWidth : 400) + 18), behavior: reduce ? 'auto' : 'smooth' });
    }));
  });

  // sources x targets grid: one video per source row, a real/game switch, one clock
  const tg = $('#tgrid'), tgVids = $$('video', tg), tgTabs = $$('[data-set]', $('#matrix'));
  let tgSet = 'real', tgSeen = false;
  const tgClock = makeClock($('[data-clock="matrix"]'), 128,
    p => tgVids.forEach(v => { load(v); v.pause(); if (v.duration) v.currentTime = p * v.duration; }),
    on => tgVids.forEach(v => { if (!on) v.pause(); else if (tgSeen) play(v); }));
  new IntersectionObserver(es => {
    tgSeen = es[0].isIntersecting;
    tgVids.forEach(v => { if (tgSeen) { load(v); if (tgClock.playing) play(v); } else v.pause(); });
  }, { rootMargin: '200px 0px' }).observe(tg);
  const tgTick = () => {
    const m = tgVids[0];
    if (tgClock.playing && m.duration) {
      tgClock.show(m.currentTime / m.duration);
      tgVids.slice(1).forEach(v => { if (v.duration && Math.abs(v.currentTime - m.currentTime) > 0.1) v.currentTime = m.currentTime; });
    }
    requestAnimationFrame(tgTick);
  };
  requestAnimationFrame(tgTick);
  tgTabs.forEach(b => b.addEventListener('click', () => {
    if (b.dataset.set === tgSet) return;
    tgSet = b.dataset.set;
    tgTabs.forEach(x => x.setAttribute('aria-selected', String(x === b)));
    $$('span[data-real]', $('.tg-head', tg)).forEach(s => { s.textContent = s.dataset[tgSet]; });
    const t0 = tgVids[0].currentTime || 0;
    tgVids.forEach(v => {
      v.poster = v.dataset[tgSet + 'Poster']; v.dataset.src = v.dataset[tgSet];
      if (!v.getAttribute('src')) return;
      v.addEventListener('loadeddata', () => { v.currentTime = t0; if (tgClock.playing && tgSeen) play(v); }, { once: true });
      v.src = v.dataset[tgSet];
    });
  }));

  // key primitives (12-03): the twelve simulator clips play together while their section is on screen
  const kpr = $('#key-primitives');
  if (kpr && !reduce) {
    const kprVids = $$('video', kpr);
    new IntersectionObserver(es => {
      if (es[0].isIntersecting) kprVids.forEach(play); else kprVids.forEach(v => v.pause());
    }, { threshold: 0.25 }).observe(kpr);
  }

  // keyboard player (12-02): scene tabs, on-screen keys, numbered combinations; one tiled video per scene (keys 4 x 3,
  // combinations 3 x 3), cropped by positioning the video inside a square frame
  const kb = $('#keyboard'), pad = $('#kb-pad');   // 12-03: the scene/press-count line under the key name removed (user)
  const keyBtns = $$('.key', pad), comboBtns = $$('.kp-combo', kb), sceneBtns = $$('.kp-scene', kb);
  const kpTabs = $$('[data-kpset]', kb), strips = $$('[data-kpstrip]', kb);
  const vKeys = $('#kp-keys'), vCombo = $('#kp-combo'), start = $('#kp-start');
  const KEYMAP = { w: 'w', a: 'a', s: 's', d: 'd', r: 'r', f: 'f', q: 'q', e: 'e',
    arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right' };
  const TILE = { w: 0, s: 1, a: 2, d: 3, r: 4, f: 5, left: 6, right: 7, up: 8, down: 9, q: 10, e: 11 };
  // The diagram integrates the requested simulator motions. It never estimates poses
  // from the output or projects the learned high-dimensional matrices into 3D.
  const moves = { w:[2,.1], s:[2,-.1], a:[0,-.05], d:[0,.05], r:[1,-.05], f:[1,.05] };
  const turns = { left:[1,-2.5], right:[1,2.5], up:[0,2.5], down:[0,-2.5], q:[2,-1.25], e:[2,1.25] };
  const shift = (p, axis, dist) => p.map((x,i) => x + axis[i] * dist);
  function advance({p, basis}, keys) {
    basis = basis.slice();
    for (const k of keys) {
      if (moves[k]) {
        const [j, d] = moves[k];
        p = shift(p, basis[j], d);
      } else {
        const [j, degrees] = turns[k], a = degrees * Math.PI / 180;
        const l = (j+1)%3, r = (j+2)%3, u = basis[l], v = basis[r];
        basis[l] = u.map((x,i) => x*Math.cos(a) + v[i]*Math.sin(a));
        basis[r] = v.map((x,i) => x*Math.cos(a) - u[i]*Math.sin(a));
      }
    }
    return {p, basis};
  }

  const canvas = $('#kp-path'), ctx = canvas.getContext('2d');
  const scrub = $('#kp-scrub'), toggle = $('#kp-play'), clips = $('#kp-clips');
  const byKey = Object.fromEntries(keyBtns.map(b => [b.dataset.key, b]));
  const glyph = k => $('b',byKey[k]).textContent;
  // U_D names the D clip's action. U_t abbreviates U_{0,t} relative to the last context frame.
  const framesPerPress = 4, fps = 16;
  const matrix = k => '<i>U</i><sub>' + glyph(k) + '</sub>';
  const accumulated = frame => '<i>U</i><sub>' + frame + '</sub>';
  const keyName = k => byKey[k].getAttribute('aria-label');
  let poses = [], steps = [], shown = -1;

  function drawPath(step) {
    if (!poses.length) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(3, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
      canvas.width = Math.round(w*ratio); canvas.height = Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const red = '#ff635b', white = '#f5f6f8', gray = '#888f98';
    const line = (points, stroke, width, fill) => {
      ctx.beginPath();
      points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
      ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.lineJoin = 'round';
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      ctx.stroke();
    };
    const dot = ([x,y], r, color) => {
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fill();
    };
    const k = steps[0].keys[0], rotation = poses.every(o => o.p === poses[0].p);
    const project = ([x,y,z]) => [.866*x + .5*z, .25*x + .866*y - .433*z];
    const size = Math.min(w/2,h), mid = [w/2,h/2];
    let path, point;
    if (rotation) {
      // For a turn in place, trace the viewing direction (camera up for roll).
      const [axis, degrees] = turns[k];
      const r = size * .68;
      const angle = i => (axis === 0 ? 0 : -Math.PI/2) + (axis === 0 ? -1 : 1)*degrees*i*Math.PI/180;
      const dir = i => [Math.cos(angle(i)), Math.sin(angle(i))];
      const origin = axis === 0 ? [mid[0]-r*.47, mid[1]-r*dir(poses.length-1)[1]/2] : [mid[0]-r*dir(poses.length-1)[0]/2,mid[1]+r*.47];
      path = poses.map((o,i) => shift(origin,dir(i),r));
      for (let i=0; i<poses.length; i+=4) line([origin,path[i]],'#454b55',1);
      line([origin,path[step]],red,2);
      dot(origin,4,white);
      ctx.fillStyle = gray; ctx.font='11px system-ui'; ctx.textAlign='center';
      ctx.fillText(axis === 2 ? 'Camera up' : 'View direction',mid[0],h-6);
    } else {
      const coords = poses.map(o => project(o.p));
      const bounds = [0,1].map(j => {
        const a = coords.map(p => p[j]); return [Math.min(...a), Math.max(...a)];
      });
      const scale = Math.min(...bounds.map(([lo,hi],j) => ([w,h][j]-.43*size)/(hi-lo || .001)));
      const center = bounds.map(([lo,hi]) => (lo+hi)/2);
      point = p => project(p).map((x,i) => mid[i] + scale*(x-center[i]));
      path = poses.map(o => point(o.p));
      const ground = Math.max(...poses.map(o=>o.p[1])) + .08*size/scale;
      const d = Math.max(16,.14*size)/scale;
      for (let i=-22; i<=22; ++i) {
        for (const order of [0,1]) {
          const grid = s => point(order ? [i*d,ground,s*d] : [s*d,ground,i*d]);
          line([grid(-30),grid(30)],'#252b33',.8);
        }
      }
      const shadow = poses.map(({p:[x,,z]}) => point([x,ground,z]));
      line(shadow.slice(0,step+1),'#080b0e',2);
      for (let i=0; i<=step; i+=4) line([path[i],shadow[i]],'#49505b',.8);
      line([path[step],shadow[step]],'#646b75',1);
    }
    ctx.setLineDash([3,5]); line(path,'#838b96',1.4); ctx.setLineDash([]);
    line(path.slice(0,step+1),red,2.5);
    path.forEach((p,i)=> dot(p,i===0 ? 4 : Math.min(2.6,size*.013), i===0 ? white : i<=step ? red : gray));
    if (!rotation) {
      const camera = (index, live) => {
        const {p,basis:[x,y,z]} = poses[index];
        const length = size * (live ? .15 : .09);
        const dir = project(z).map(v=>v*length);
        const front = shift(path[index],dir,1);
        const corner = (u,v) => shift(shift(front,project(x),u*length*.62),project(y),v*length*.43);
        const box = [[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]].map(([u,v])=>corner(u,v));
        const c = live ? white : '#a5acb780';
        box.slice(0,4).forEach(b=>line([path[index],b],c,live?1.25:.85));
        line(box,c,live?1.8:1,live?'#ff685863':null);
        if (live) line([corner(-.42,-1),corner(0,-1.58),corner(.42,-1)],white,1.4,white);
      };
      for (let i=0;i<step-2;i+=4) camera(i,false);
      camera(step,true);
    }
    dot(path[step],7,white); dot(path[step],4.7,red);
  }
  new ResizeObserver(() => drawPath(Math.max(1,shown))).observe(canvas);
  let kbSeen = false, scene = sceneBtns[0].dataset.scene, mode = 'key', cur = 'w', rate = 1;
  let playing = !reduce;
  const active = () => mode === 'key' ? vKeys : vCombo;
  function updatePlayback() {
    const v = active();
    if (!steps.length) return;
    if (!kbSeen || !playing) v.pause();
    if (!kbSeen) { $$('video',clips).forEach(c=>c.pause()); return; }
    load(v);
    if (playing) v.play().catch(err => {
      if (err.name === 'NotAllowedError' && v === active()) setPlaying(false);
    });
  }
  function setPlaying(on) {
    playing = on;
    toggle.textContent = playing ? 'Pause' : 'Play';
    updatePlayback();
  }
  toggle.addEventListener('click', () => setPlaying(!playing));
  // Loop the short clips together once per second of output time.
  function syncClips() {
    const output = active(), phase = output.currentTime % 1;
    const running = kbSeen && playing && !output.paused && !output.seeking && output.readyState >= 2;
    for (const v of $$('video', clips)) {
      if (!v.duration) continue;
      const t = phase * v.duration;
      if (Math.abs(v.currentTime - t) > (running ? .09 : .002)) v.currentTime = t;
      v.playbackRate = rate * v.duration;
      if (!running) v.pause();
      else if (v.paused) play(v);
    }
  }
  function showClips(keys) {
    keyBtns.forEach(b => b.setAttribute('aria-pressed', String(keys.includes(b.dataset.key))));
    for (const b of [...clips.children]) {
      if (keys.includes(b.dataset.key)) continue;
      $('video',b).pause();
      b.remove();
    }
    keys.forEach((k,i) => {
      let b = clips.querySelector('[data-key="'+k+'"]');
      if (!b) {
        b = document.createElement('div');
        b.className = 'kp-clip';
        b.dataset.key = k;
        b.innerHTML = '<video muted loop playsinline preload="auto"></video><kbd>'+glyph(k) +
          '</kbd><strong>'+keyName(k)+'</strong><span class="kp-matrix">'+matrix(k)+'</span>';
        const v = $('video',b);
        v.muted = true;
        v.setAttribute('aria-label', 'Simulator clip for '+keyName(k));
        v.addEventListener('loadedmetadata', syncClips, { once:true });
        v.src = 'media/key_'+ k +'_u4.mp4';
        clips.appendChild(b);
      }
      b.style.order = i;
      b.classList.toggle('kp-times', i > 0);
    });
  }
  function showStep(step) {
    if (step === shown || !steps.length) return;
    const seg = steps[step-1];
    if (seg !== steps[shown-1]) {
      showClips(seg.keys);
      for (const node of $('#kp-segments').children) node.setAttribute('aria-current', String(node === seg.node));
    }
    shown = step;
    syncClips();
    const product = $('#kp-product');
    const frame = step * framesPerPress, previous = frame - framesPerPress;
    const total = steps.length * framesPerPress;
    product.innerHTML = accumulated(frame) + ' = ' + accumulated(previous) + ' × ' +
      seg.keys.map(k=>'<span>'+matrix(k)+'</span>').join(' × ');
    product.setAttribute('aria-label', 'Action at frame ' + frame + ' equals the action at frame ' +
      previous + ' times ' + seg.keys.map(keyName).join(' times '));
    $('#kp-step').textContent = 'Frame '+frame+' / '+total;
    scrub.value = frame;
    scrub.setAttribute('aria-valuetext', 'Frame '+frame+' of '+total+', '+seg.keys.map(keyName).join(' and '));
    scrub.style.setProperty('--filled', 100*(step-1)/(steps.length-1)+'%');
    drawPath(step);
  }
  function seek(step) {
    const v = active();
    setPlaying(false);
    v.currentTime = (step * framesPerPress - 1) / fps;
    showStep(step);
  }
  scrub.addEventListener('input', () => seek(+scrub.value / framesPerPress));
  // Four generated frames at 16 fps per action. Drive all annotations from
  // the displayed frame, including after a seek or automatic loop.
  for (const v of [vKeys, vCombo]) {
    const sync = time => {
      if (v === active() && v.readyState >= 2 && !v.seeking) {
        v.classList.add('on');
        showStep(Math.min(steps.length, Math.floor(time * fps / framesPerPress + 1e-5)+1));
      }
    };
    v.addEventListener('loadeddata', () => sync(v.currentTime));
    v.addEventListener('seeked', () => {
      sync(v.currentTime);
      if (v === active()) syncClips();
    });
    for (const event of ['playing', 'pause', 'ratechange']) v.addEventListener(event, () => {
      if (v === active()) syncClips();
    });
    v.addEventListener('waiting', () => {
      if (v === active()) $$('video',clips).forEach(c=>c.pause());
    });
    v.addEventListener('error', () => {
      if (v === active() && v.getAttribute('src')) { $('#kp-error').hidden = false; setPlaying(false); }
    });
    if (v.requestVideoFrameCallback) {
      const frame = (_, meta) => { if (!v.paused) sync(meta.mediaTime); v.requestVideoFrameCallback(frame); };
      v.requestVideoFrameCallback(frame);
    } else {
      const tick = () => { if (kbSeen && !v.paused) sync(v.currentTime); requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
    }
  }
  function show() {
    const [v, other, cols, tile] = mode === 'key' ? [vKeys, vCombo, 4, TILE[cur]] : [vCombo, vKeys, 3, Number(cur)];
    other.pause(); other.classList.remove('on');
    v.style.width = cols*100+'%'; v.style.height = '300%';
    v.style.left = -(tile % cols)*100+'%'; v.style.top = -Math.floor(tile/cols)*100+'%';
    v.defaultPlaybackRate = rate; v.playbackRate = rate;
    $('#kp-error').hidden = true;
    if (v.readyState >= 1) v.currentTime = 0;
    v.classList.toggle('on', v.readyState >= 2 && !v.seeking);
    showStep(1);
    setPlaying(playing);
  }
  const setScene = id => {
    scene = id;
    sceneBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.scene === id)));
    $('#kp-target').textContent = sceneBtns.find(b => b.dataset.scene === id).textContent;
    start.src = `media/kp_start_${id}.jpg`;
    [vKeys, vCombo].forEach(v => { v.pause(); v.classList.remove('on'); if (v.getAttribute('src')) { v.removeAttribute('src'); v.load(); } });
    vKeys.dataset.src = `media/kp2_keys_${id}.mp4`; vCombo.dataset.src = `media/kp2_combo_${id}.mp4`;
    if (steps.length) show();
  };
  function choose(b, segments, user) {
    if (user) { b.classList.add('press'); setTimeout(() => b.classList.remove('press'), 120); }
    comboBtns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    $('#kp-preset').textContent = mode === 'key' ? glyph(cur)+' · '+keyName(cur) : $('.kp-cname',b).textContent;
    const row = $('#kp-segments');
    row.replaceChildren();
    steps = []; poses = [{p:[0,0,0],basis:[[1,0,0],[0,1,0],[0,0,1]]}];
    for (const {keys,n} of segments) {
      const node = document.createElement('button'), first = steps.length+1;
      node.type = 'button';
      node.style.flexGrow = n;
      node.textContent = (keys.length>1 ? '('+keys.map(glyph).join(' + ')+')' : glyph(keys[0]))+' ×'+n;
      node.setAttribute('aria-label','Go to frame '+(first * framesPerPress)+', '+keys.map(keyName).join(' and '));
      node.addEventListener('click', () => seek(first));
      row.appendChild(node);
      const seg = {keys,node};
      for (let i=0; i<n; ++i) { steps.push(seg); poses.push(advance(poses[poses.length-1],keys)); }
    }
    scrub.max = steps.length * framesPerPress;
    shown = -1;
    show();
  }
  const pickKey = (k,user) => {
    if (!byKey[k]) return;
    mode = 'key'; cur = k;
    choose(byKey[k],[{keys:[k],n:16}],user);
  };
  const pickCombo = (c,user) => {
    const b = comboBtns[c]; if (!b) return;
    mode = 'combo'; cur = String(c);
    choose(b,b.dataset.segs.split(';').map(x => {
      const [keys,n] = x.split(':'); return {keys:keys.split(' '),n:Number(n)};
    }),user);
  };
  keyBtns.forEach(b => b.addEventListener('click', () => pickKey(b.dataset.key, true)));
  comboBtns.forEach((b, c) => b.addEventListener('click', () => pickCombo(c, true)));
  sceneBtns.forEach(b => b.addEventListener('click', () => setScene(b.dataset.scene)));
  // scene strip arrows (12-03): shown over the strip's edge while the active strip has more scenes to that side
  const kpWrap = $('.kp-strips', kb), kpNav = $$('.kp-nav', kb);
  const kpNavState = () => {
    const s = strips.find(x => !x.hidden);
    if (!s) return;
    const over = s.scrollWidth - s.clientWidth, l = s.scrollLeft > 2, r = s.scrollLeft < over - 2;
    kpNav[0].hidden = !l; kpNav[1].hidden = !r;
    kpWrap.classList.toggle('more-l', l); kpWrap.classList.toggle('more-r', r);
  };
  strips.forEach(s => s.addEventListener('scroll', kpNavState, { passive: true }));
  addEventListener('resize', kpNavState);
  kpNav.forEach(b => b.addEventListener('click', () => {
    const s = strips.find(x => !x.hidden);
    s.scrollBy({ left: Number(b.dataset.dir) * s.clientWidth * 0.8, behavior: reduce ? 'auto' : 'smooth' });
  }));
  requestAnimationFrame(kpNavState);
  kpTabs.forEach(t => t.addEventListener('click', () => {
    kpTabs.forEach(x => x.setAttribute('aria-selected', String(x === t)));
    strips.forEach(s => { s.hidden = s.dataset.kpstrip !== t.dataset.kpset; });
    kpNavState();
    const first = $('.kp-scene', strips.find(s => !s.hidden));
    if (first) setScene(first.dataset.scene);
  }));
  $$('[data-rate]', kb).forEach(b => b.addEventListener('click', () => {
    rate = Number(b.dataset.rate);
    $$('[data-rate]', kb).forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    [vKeys, vCombo].forEach(v => { v.defaultPlaybackRate = rate; v.playbackRate = rate; });
  }));
  new IntersectionObserver(([entry]) => {
    kbSeen = entry.isIntersecting;
    updatePlayback();
  }, { threshold: 0 }).observe($('#kp-frame'));
  pad.addEventListener('pointerdown', () => pad.focus({ preventScroll: true }));
  document.addEventListener('keydown', e => {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target; if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    const inside = pad.contains(document.activeElement);
    if (/^[1-9]$/.test(e.key)) {
      if (!(inside || kbSeen) || Number(e.key) > comboBtns.length) return;
      e.preventDefault(); pickCombo(Number(e.key) - 1, true); return;
    }
    const k = KEYMAP[e.key.toLowerCase()]; if (!k) return;
    if (e.key.startsWith('Arrow') ? !inside : !(inside || kbSeen)) return;
    e.preventDefault(); pickKey(k, true);
  });
  setScene(scene);
  // 12-07: Spiral plays first (유현우: "spiral이 가장 시각적으로 충격적인거같아요"; user: "다 반영하자")
  pickCombo(comboBtns.findIndex(b => b.querySelector('.kp-cname').textContent === 'Spiral'), false);

  // comparison frame clock (v1.25): the videos carry only the tiles, so the bar and the counter are drawn here; frame =
  // the path data's clock (lead 1 s of held first frame, 12 fps), as the camera paths use it. 12-03: the bar seeks (click
  // or drag) and the button at its left, or a click on the videos, pauses and plays; the supp player's own button and
  // knob were placed for the old videos' burned-in bar and are no longer added to these videos (build.py)
  $$('.cmp-bar').forEach(bar => {
    const card = bar.closest('.video-card'), video = $('video.long-gen', card), grid = $('.path-grid', card);
    const n = Number(bar.dataset.frames), fill = $('.cmp-fill', bar), count = $('.cmp-count', bar);
    const track = $('.cmp-track', bar), btn = $('.cmp-play', bar);
    const clock = () => { const d = grid && grid.pathData; return d ? [d.lead || 0, d.fps] : [1, 12]; };
    let shown = -1, paused = null, dragging = false;
    const tick = () => {
      const [lead, fps] = clock();
      const f = Math.max(1, Math.min(n, Math.floor((video.currentTime - lead) * fps) + 1));
      if (f !== shown) { shown = f; fill.style.width = (100 * f / n) + '%'; count.textContent = `Frame ${f} / ${n}`; }
      if (video.paused !== paused) { paused = video.paused; btn.textContent = paused ? '\u25B6 Play' : '\u275A\u275A Pause'; }
      requestAnimationFrame(tick);
    };
    tick();
    const seek = e => {
      const r = track.getBoundingClientRect(), [lead, fps] = clock();
      const f = Math.max(1, Math.min(n, Math.ceil(n * (e.clientX - r.left) / r.width)));
      video.currentTime = lead + (f - 0.5) / fps;
    };
    track.addEventListener('pointerdown', e => {
      dragging = true; if (track.setPointerCapture) track.setPointerCapture(e.pointerId); seek(e); e.preventDefault();
    });
    track.addEventListener('pointermove', e => { if (dragging) seek(e); });
    ['pointerup', 'pointercancel'].forEach(t => track.addEventListener(t, () => { dragging = false; }));
    const toggle = () => { if (video.paused) video.play().catch(() => {}); else video.pause(); };
    btn.addEventListener('click', toggle);
    video.addEventListener('click', toggle);
  });

  // BibTeX copy
  const copy = $('#copy-bib');   // absent while build.py SHOW_BIBTEX = False (12-03)
  if (copy) copy.addEventListener('click', () => {
    const text = $('#bib').textContent;
    const done = () => { copy.textContent = 'Copied'; setTimeout(() => { copy.textContent = 'Copy'; }, 1500); };
    const select = () => { const r = document.createRange(); r.selectNodeContents($('#bib')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); copy.textContent = 'Selected'; };
    try { navigator.clipboard.writeText(text).then(done, select); } catch (e) { select(); }
  });
})();
