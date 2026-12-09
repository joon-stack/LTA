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
  const capKey = $('#kp-cap-key'), capName = $('#kp-cap-name');
  // source video (12-07): the 4-frame primitive unit of the keys held now (one key: frames 0-4 of its simulator clip; keys
  // held together: one rendered unit of their composed motion), looping; under it a small clip of each held key, in the
  // written order (user: "키에 맞게 4키씩", "d, <-, f 비디오를 조그맣게")
  const srcVids = $$('.kp-src-v', kb), minis = $$('.kp-mini', kb), miniVids = minis.map(m => $('video', m));
  const KEYMAP = { w: 'w', a: 'a', s: 's', d: 'd', r: 'r', f: 'f', q: 'q', e: 'e',
    arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right' };
  const TILE = { w: 0, s: 1, a: 2, d: 3, r: 4, f: 5, left: 6, right: 7, up: 8, down: 9, q: 10, e: 11 };
  let kbSeen = false, scene = sceneBtns[0].dataset.scene, mode = 'key', cur = 'w', rate = 2, segs = [];   // 12-02: 2x by default (user)
  const active = () => (mode === 'key' ? vKeys : vCombo);
  const place = () => {
    const [v, cols, rows, t] = mode === 'key' ? [vKeys, 4, 3, TILE[cur]] : [vCombo, 3, 3, Number(cur)];
    v.style.width = `${cols * 100}%`; v.style.height = `${rows * 100}%`;
    v.style.left = `${-(t % cols) * 100}%`; v.style.top = `${-Math.floor(t / cols) * 100}%`;
  };
  const show = () => {
    const v = active(), other = v === vKeys ? vCombo : vKeys;
    other.pause(); other.classList.remove('on');
    place();
    if (!kbSeen) return;
    v.playbackRate = rate; v.defaultPlaybackRate = rate;
    if (v.readyState >= 2) { v.currentTime = 0; v.classList.add('on'); play(v); return; }
    v.addEventListener('loadeddata', () => { v.currentTime = 0; if (active() === v) { v.classList.add('on'); play(v); } }, { once: true });
    load(v);
  };
  const setScene = id => {
    scene = id;
    sceneBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.scene === id)));
    start.src = `media/kp_start_${id}.jpg`;
    [vKeys, vCombo].forEach(v => { v.pause(); v.classList.remove('on'); if (v.getAttribute('src')) { v.removeAttribute('src'); v.load(); } });
    vKeys.dataset.src = `media/kp2_keys_${id}.mp4`; vCombo.dataset.src = `media/kp2_combo_${id}.mp4`;
    show(); caption();
  };
  const upper = s => s.charAt(0).toUpperCase() + s.slice(1);
  const caption = () => {
    if (mode === 'key') {
      const b = keyBtns.find(x => x.dataset.key === cur);
      capKey.textContent = b.querySelector('b').textContent; capName.textContent = upper(b.querySelector('small').textContent);
    } else {
      const b = comboBtns[Number(cur)];
      capKey.textContent = b.querySelector('.kp-num').textContent; capName.textContent = b.querySelector('.kp-cname').textContent;
    }
  };
  const light = keys => keyBtns.forEach(x => x.setAttribute('aria-pressed', String(keys.includes(x.dataset.key))));
  const restart = v => {
    v.defaultPlaybackRate = rate; v.playbackRate = rate;
    if (v.readyState >= 1) v.currentTime = 0;
    if (kbSeen) play(v);
  };
  const setSrc = keys => {
    const id = keys.join(' ');
    srcVids.forEach(v => {
      if (v.dataset.keys !== id) { v.pause(); v.hidden = true; return; }
      v.hidden = false; restart(v);
    });
    minis.forEach((m, i) => {
      const at = keys.indexOf(m.dataset.key);
      if (at < 0) { miniVids[i].pause(); m.hidden = true; return; }
      m.hidden = false; m.style.order = at; m.classList.toggle('kp-x', at > 0); restart(miniVids[i]);   // 12-09: red × before each key after the first
    });
  };
  const srcPlay = on => [...srcVids, ...miniVids].forEach(v => {
    if (on && !v.hidden && !(v.parentElement.hidden)) play(v); else v.pause();
  });
  const pressAnim = b => { b.classList.add('press'); setTimeout(() => b.classList.remove('press'), 120); };
  const pickKey = (k, user) => {
    const b = keyBtns.find(x => x.dataset.key === k); if (!b) return;
    mode = 'key'; cur = k; segs = [];
    light([k]); setSrc([k]); comboBtns.forEach(x => x.setAttribute('aria-pressed', 'false'));
    if (user) pressAnim(b);
    show(); caption();
  };
  const pickCombo = (c, user) => {
    const b = comboBtns[c]; if (!b) return;
    mode = 'combo'; cur = String(c);
    comboBtns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    if (user) pressAnim(b);
    segs = b.dataset.segs.split(';').map(x => { const [keys, n] = x.split(':'); return { keys: keys.split(' '), n: Number(n) }; });
    let acc = 0; segs.forEach(sg => { sg.from = acc; acc += sg.n; });
    light(segs[0].keys); setSrc(segs[0].keys); lastSeg = -1;
    show(); caption();
  };
  // during a combination, light the keys held at the current frame (16 fps, 4 frames per press) and show their unit
  let lastSeg = -1;
  const tick = () => {
    const v = active();
    const press = v.classList.contains('on') ? Math.min(31, Math.floor(v.currentTime * 16 / 4)) : -1;
    if (mode === 'combo' && press >= 0 && segs.length) {
      const n = segs.findIndex(sg => press >= sg.from && press < sg.from + sg.n);
      if (n !== lastSeg && n >= 0) { lastSeg = n; light(segs[n].keys); setSrc(segs[n].keys); }
    } else lastSeg = -1;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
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
    [...srcVids, ...miniVids].forEach(v => { v.defaultPlaybackRate = rate; v.playbackRate = rate; });
  }));
  new IntersectionObserver(es => {
    kbSeen = es[0].intersectionRatio >= 0.35;
    if (kbSeen) show();
    else { [vKeys, vCombo].forEach(v => v.pause()); }
    srcPlay(kbSeen);
  }, { threshold: [0, 0.35, 1] }).observe(kb);
  pad.addEventListener('pointerdown', () => pad.focus({ preventScroll: true }));
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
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
