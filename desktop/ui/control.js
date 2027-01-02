'use strict';
const $ = s => document.querySelector(s), call = (cmd, args) => window.__TAURI__.core.invoke(cmd, args);
const show = (s, on) => { $(s).hidden = !on; }, text = (s, t) => { if ($(s).textContent !== t) $(s).textContent = t; };
const say = (s, t) => { text(s, t || ''); show(s, !!t); };
const gb = n => n >= 1e9 ? (n / 1e9).toFixed(1) + ' GB' : Math.max(1, Math.round(n / 1e6)) + ' MB';      // as in the guides: 3.3 GB for gemma3:4b
const WHAT = { completion: 'chat', vision: 'reads pictures', tools: 'works for agents', embedding: 'for searching files, not chat', thinking: 'thinks first, slower' };
// a "thinking" model spends its answer on reasoning, and did badly as an agent in our tests
const about1 = c => c.filter(x => !(x === 'tools' && c.includes('thinking'))).map(x => WHAT[x] || x).join(', ');
let joining = false, last = '', S = null;
const sure = new Set(); let stays = '';      // models whose Remove was pressed once (the list may be drawn again before the second click), and why one is still here

/* A part of Windows that models need is missing. The sentence comes from Shanidar; its address becomes a link. The app never gets or starts it itself. */
let cantText = null;
function cantRun(c) {
  show('#cant', !!c); if (!c) { cantText = null; text('#cants', ''); return; }
  if (c.text === cantText) return;      // it is read out once, and the link keeps the focus
  cantText = c.text; const [before, ...after] = c.text.split(c.url), a = el('button', 'link', c.url); a.type = 'button'; a.title = 'Opens in your browser'; a.style.overflowWrap = 'anywhere';
  a.onclick = () => call('model_page', { name: 'microsoft-runtime' });
  $('#cantt').replaceChildren(before, a, after.join(c.url));
}
$('#again').onclick = async () => {
  const b = $('#again'); b.disabled = true; text('#cants', 'Checking…');
  await new Promise(r => setTimeout(r, 3300)); await poll();      // the helper looks at most every 3 seconds
  b.disabled = false; if (S?.cant_run) { text('#cants', 'Still missing.'); b.focus(); }
};

const FROM = { huggingface: 'from Hugging Face', url: 'from a link', file: 'from a file' };
const CHECKED = { publisher: 'matches the publisher’s checksum', yours: 'matches the checksum you gave', no: 'nobody vouches for this file' };
/* Memory ran out on this PC. p: from the helper. now: next to the state, while it lasts. past: a line below, for a day. */
function memory(p, sharing) {
  const at = p.last_memory_stop_at, n = p.memory_stops_24h, age = Date.now() / 1000 - at;
  const often = n >= 3 ? ` This happened ${n} times in the last 24 hours. A smaller model may suit this PC better.` : '';
  const recent = !!at && age < 3600, now = !p.low_memory ? '' : recent ? 'Shanidar closed the AI model to free memory for your programs. ' + (sharing ? 'Questions from other people wait until there is enough again.' : 'Closing other programs can help.') + often : sharing ? 'Waiting: this PC is low on memory.' : '';
  const d = new Date(at * 1000), past = at && age < 86400 ? `${d.toDateString() === new Date().toDateString() ? 'At' : 'Yesterday at'} ${d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', hour12: false })} Shanidar closed ${p.last_memory_stop_model || 'an AI model'} because memory was low. The question was handed back.${sharing ? ' This doesn’t lower your PC’s reliability.' : ''}${often}` : '';
  return { now, past, recent };
}
function el(tag, cls, t) { const e = document.createElement(tag); if (cls) e.className = cls; if (t) e.textContent = t; return e; }
function models(s) {
  const busy = s.download?.state === 'downloading', key = JSON.stringify([s.models, busy, s.engine_size, s.mode, !!s.cant_run]);
  if (key === last) return;      // keep focus and hover while only the progress moves
  last = key;
  $('#models').replaceChildren(...s.models.map(m => {
    const outside = m.source !== 'catalogue', d = el('div', 'model'), about = el('div', 'small'), act = el('div', 'act');
    about.append(`${gb(m.size)} · ${about1(m.caps)} · `, licence(m));
    if (outside) {
      about.append(el('div', '', `${FROM[m.source] || 'from elsewhere'}, ${CHECKED[m.verified] || CHECKED.no}. Runs only in the sandbox.`));
      if (s.mode === 'group') {
        const l = el('label', 'tick'), c = el('input'); c.type = 'checkbox'; c.checked = m.shared;
        c.onchange = async () => draw(await call('share_model', { name: m.name, on: c.checked }));
        l.append(c, 'May answer other people when I share this PC'); about.append(l);
      }
    }
    if (!m.installed && !m.disk_ok) about.append(el('div', 'bad', 'Not enough free space on this disk.'));
    else if (!m.roomy) about.append(el('div', 'bad', 'Probably too big for this PC’s memory. It may be very slow.'));
    if (!m.installed) sure.delete(m.name);
    const b = el('button'), name = t => { b.textContent = t; b.setAttribute('aria-label', `${t}: ${m.name}`); }, ask = () => name(sure.has(m.name) ? 'Click again to remove' : 'Remove');
    b.disabled = busy || (!m.installed && (!m.disk_ok || !!s.cant_run));
    if (m.installed) { ask(); b.onclick = async () => {
      stays = ''; say('#merr', '');
      if (!sure.has(m.name)) { sure.add(m.name); return ask(); }
      sure.delete(m.name); b.disabled = true; name('Removing…');
      try { const r = await call('remove_model', { name: m.name }); turn++; draw(r); }
      catch (e) { stays = `${m.name} was not removed. If another program is using it, close that and try again. (${e})`; last = ''; draw(S); }      // the list again, with a button that works
    }; }
    else { name(`Download ${gb(m.size)}`); b.onclick = async () => { stays = ''; say('#merr', (await call('download', { name: m.name, lookupId: '' })).error); poll(); }; }
    const n = el('b', '', m.name); if (m.installed) n.append(el('span', 'small ok', '  on this PC'));
    act.append(b); d.append(n, act, about); return d;
  }));
}
function licence(m) {
  if (!m.license) return el('b', 'bad', 'Licence not stated');
  const hub = m.source === 'catalogue' || m.source === 'huggingface', x = el(hub ? 'button' : 'span', hub ? 'link' : '', `Licence: ${m.license}`);
  if (hub) { x.type = 'button'; x.title = 'Open the model’s page and licence in your browser'; x.onclick = () => call('model_page', { name: m.name }); }
  return x;
}

/* look up, show, then download exactly that. Every name, licence and warning is somebody else's text: always textContent. */
let looking = 0;
async function lookUp(cmd, args, wait) {
  const n = ++looking; say('#lerr', ''); show('#found', false); say('#lwait', wait); $('#lgo').disabled = $('#lfile').disabled = true;
  let r; try { r = await call(cmd, args); } catch (e) { r = { error: String(e) }; }
  if (n !== looking) return;
  $('#lgo').disabled = $('#lfile').disabled = false; say('#lwait', '');
  if (!r) return;                                  // the file picker was closed
  if (r.error) return say('#lerr', cap(r.error));
  drawFound(r);
}
const cap = t => { t = String(t); return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?)]$/.test(t) ? '' : '.'); };
const FITS = { gpu: 'Fits this PC’s graphics card', memory: 'Fits this PC’s memory, but not a graphics card, so it will be slower', no: 'Too big for this PC' };
function drawFound(r) {
  const box = $('#found'), kids = [el('b', '', r.name)], facts = el('div', 'small'), list = el('ul');
  facts.append(`${gb(r.size)} · ${about1(r.caps)} · `, licence(r)); kids.push(facts);
  if (r.choices.length > 1) {
    const l = el('label', '', 'Version '), sel = el('select');
    sel.append(...r.choices.map(c => { const o = el('option', '', `${c.quant} · ${gb(c.size)}${c.fits === 'no' ? ' · too big for this PC' : ''}`); o.value = c.quant; o.selected = c.quant === r.quant; return o; }));
    sel.onchange = () => lookUp('look_up', { text: `hf.co/${r.repo}:${sel.value}` }, 'Looking up that version…');
    l.append(sel); kids.push(l);
  }
  if (!r.problem) { list.append(el('li', '', cap(r.why))); if (!/\bfits\b/.test(r.why)) list.append(el('li', '', FITS[r.fits] + '.')); if (r.will_sandbox) list.append(el('li', '', 'Runs only in a sandbox without internet or your files.')); }
  list.append(...r.warnings.map(w => el('li', '', w))); if (list.children.length) kids.push(list);
  const row = el('div', 'row');
  if (r.problem) kids.push(el('p', 'bad', cap(r.problem)));
  else { const b = el('button', 'main', `${r.source === 'file' ? 'Add' : 'Download'} ${gb(r.size)}`);
    b.onclick = async () => { b.disabled = true; const x = await call('download', { name: r.name, lookupId: r.lookup_id }); if (x.error) { b.disabled = false; return say('#lerr', cap(x.error)); } show('#found', false); $('#lname').value = ''; $('#mh').scrollIntoView({ block: 'start' }); poll(); };
    row.append(b); }
  const no = el('button', '', 'Cancel'); no.onclick = () => show('#found', false); row.append(no); kids.push(row);
  box.replaceChildren(...kids); show('#found', true);
}
function draw(s) {
  if (!s || s.error) return; S = s;
  const local = s.mode === 'local';
  if (s.mode) joining = false;
  say('#problem', s.problem);
  show('#start', !s.mode && !joining); show('#join', !s.mode && joining); show('#home', !!s.mode); show('#open', !!s.mode && (!local || s.models.some(m => m.installed && !m.caps.includes('embedding'))));
  $('#open').disabled = s.busy; text('#open', s.busy ? 'Starting…' : s.problem ? 'Try again' : 'Open Shanidar');
  if (!s.mode) return;
  text('#hh', local ? 'AI on this PC' : 'Your group');
  const have = s.models.some(m => m.installed && !m.caps.includes('embedding'));
  text('#hp', !local ? `${s.group} · signed in as ${s.account}` : s.cant_run ? 'One thing is missing before models can run.' : have ? 'Ready. Press “Open Shanidar” to chat.' : 'Download a model to start. If you’re not sure, take gemma3:4b.');
  text('#mfree', (s.engine_size ? `The first download also gets the engine that runs models (${gb(s.engine_size)}). ` : '') + `Free space: ${gb(s.free_disk)}.` + (local ? '' : ' You only need models here if this PC is used in the group.'));
  text('#folder', s.folder); cantRun(s.cant_run); models(s); show('#suregroup', !local);
  const d = s.download, on = d?.state === 'downloading'; show('#dl', on);
  if (on) { text('#dlt', d.what === 'engine' ? (d.total ? `Getting the engine: ${gb(d.done)} of ${gb(d.total)}` : 'Checking the engine…') : `Getting ${d.model}: ${gb(d.done)} of ${gb(d.total || 1)}`); $('#dlp').value = d.total ? d.done / d.total : 0; }
  else if (d?.state === 'failed') say('#merr', `${d.model} was not downloaded: ${d.error}`);
  else if (d?.state === 'stopped') say('#merr', 'Download stopped. Start it again to carry on from the same point.');
  else if (d?.state === 'done') say('#merr', '');
  if (stays) say('#merr', stays);
  show('#sharing', !local);
  if (!local) {
    const p = s.pc || {}, live = p.on || p.starting, use = live ? p.use : 'off', sharing = use === 'share';
    text('#sstate', p.starting ? 'Starting…' : !p.on ? 'Not used' : p.paused ? 'Paused' : sharing && p.approved === false ? (p.said_no ? 'The host said no' : 'Waiting for approval') : sharing ? 'Shared' : 'Only for you');
    const sandbox = p.sandbox && p.sandbox !== 'none', mem = p.on && !p.paused ? memory(p, sharing) : {};
    const low = mem.now && have && !p.busy && !(sharing && (p.approved === false || p.sandbox && !sandbox)) ? mem.now : '';
    $('#sdot').className = 'dot' + (p.on && !p.paused && !low && !(sharing && p.approved === false) ? ' on' : live ? ' wait' : '');
    text('#swhy', !p.on || p.paused ? '' : !have ? 'It has no model yet, so it can’t answer. Download one below.' : !sharing ? low : p.approved === false ? p.said_no ? 'It works only for you. Only the person who runs the group can change that.' : 'It works only for you until the person who runs the group approves it.' : p.busy ? 'Answering a question now.' : p.sandbox && !sandbox ? 'The sandbox check didn’t pass on this PC, so it takes no questions from others.' : low ? low : p.in_use ? 'Waiting: you’re using this PC.' : 'Ready for questions.');
    const past = low && mem.recent ? '' : mem.past;      // the same news once
    say('#smem', past);
    text('#ssay', [low, past].filter(Boolean).join(' '));      // read out when it changes, not every second
    if (!choosing) for (const r of document.querySelectorAll('[name=use]')) r.checked = r.value === use;
    show('#soff', choosing); show('#scode', !s.joined); show('#pcnew', s.joined); show('#son', p.on && sharing); text('#pause', p.paused ? 'Resume' : 'Pause');
    say('#serr', p.error || shareErr);
    if (!$('#pcn').value) $('#pcn').value = s.pc_name;
  }
}
let shareErr = '', choosing = false;     // choosing: "Share it" is picked but not confirmed yet
async function usePc(mode) { shareErr = (await call('use_pc', { mode, code: $('#code').value, name: $('#pcn').value })).error || ''; if (!shareErr) { choosing = false; $('#code').value = ''; } poll(); }
for (const r of document.querySelectorAll('[name=use]')) r.onchange = () => { shareErr = ''; choosing = r.value === 'share'; if (choosing) draw(S); else usePc(r.value); };
$('#unshare').onclick = () => { choosing = false; shareErr = ''; draw(S); };
let turn = 0;      // a click changed things while this answer was on its way: then it's old, and would undo what the click shows
async function poll() { const n = turn; try { const s = await call('state'); if (n === turn) draw(s); } catch (e) {} }
$('#local').onclick = async e => { e.target.disabled = true; text('#local', 'Starting…'); const s = await call('use_this_pc'); turn++; draw(s); e.target.disabled = false; text('#local', 'Use AI on this PC'); };
$('#group').onclick = () => { turn++; joining = true; draw(S); $('#jurl').focus(); };
$('#jback').onclick = () => { joining = false; draw(S); };
$('#jnew').onchange = e => { show('#jinvl', e.target.checked); text('#jgo', e.target.checked ? 'Make account and join' : 'Join'); };
$('#jform').onsubmit = e => { e.preventDefault(); join(false); };
async function join(acceptHttp) { say('#jerr', ''); show('#jask', false); show('#jrow', true); $('#jgo').disabled = true;
  let r; try { r = await call('join', { address: $('#jurl').value, name: $('#jname').value, password: $('#jpass').value, invite: $('#jinv').value, new: $('#jnew').checked, acceptHttp }); } catch (x) { r = { error: String(x) }; }
  $('#jgo').disabled = false; if (r.ask) { text('#jaskt', r.ask); show('#jask', true); show('#jrow', false); $('#jno').focus(); } else if (r.error) say('#jerr', r.error); else { $('#jpass').value = ''; turn++; draw(r); } }
$('#jyes').onclick = () => join(true); $('#jno').onclick = () => { show('#jask', false); show('#jrow', true); $('#jurl').focus(); };
$('#lform').onsubmit = e => { e.preventDefault(); const t = $('#lname').value.trim(); if (!t) return;
  if (/\.gguf$/i.test(t) && !/^https?:|^(www\.)?(hf\.co|huggingface\.co)\//i.test(t)) return say('#lerr', 'For a file on this PC, press “Open a .gguf file…”.');
  lookUp('look_up', { text: t }, 'Looking it up. The first time, Shanidar also checks this PC’s sandbox…'); };
$('#lfile').onclick = () => lookUp('open_file', {}, 'Reading the file…');
$('#open').onclick = () => { $('#open').disabled = true; call('open_shanidar'); };
$('#quit').onclick = () => call('quit');
$('#dlx').onclick = () => call('stop_download');
$('#share').onclick = () => usePc('share');
$('#pause').onclick = async () => { await call('pause_sharing', { on: !S.pc.paused }); poll(); };
$('#change').onclick = () => show('#sure', true); $('#no').onclick = () => show('#sure', false);
$('#yes').onclick = async () => { show('#sure', false); sure.clear(); stays = ''; last = ''; const s = await call('change'); turn++; $('#pcn').value = ''; draw(s); };
poll(); setInterval(() => { if (!document.hidden) poll(); }, 1000);
