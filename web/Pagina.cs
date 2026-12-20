// Pagina.cs — la pagina web (HTML + CSS + JavaScript in un unico testo, niente file esterni né internet).
static class Pagina
{
    public const string Html = """"
<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>inverenza-z</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%235b8def'/%3E%3Cpath d='M10 10h12L10 22h12' stroke='white' stroke-width='3' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<style>
  :root {
    --sfondo: #0b0d12; --pannello: #12151c; --pannello2: #181c25; --pannello3: #1f2430; --bordo: #232937; --bordo2: #2e3546;
    --testo: #e6e9ef; --tenue: #8a93a6; --tenue2: #5f687b;
    --accento: #5b8def; --accento2: #4a7bdc; --accentoT: rgba(91,141,239,.14);
    --verde: #3fb950; --rosso: #f0544c; --giallo: #d9a33a;
    --term: #07090d; --termTesto: #d7dce5;
    --ombra: 0 1px 2px rgba(0,0,0,.25), 0 4px 16px rgba(0,0,0,.18);
    --r: 10px;
  }
  :root[data-tema=chiaro] {
    --sfondo: #f4f6f9; --pannello: #ffffff; --pannello2: #f3f5f8; --pannello3: #e9edf2; --bordo: #e1e5eb; --bordo2: #cfd5de;
    --testo: #1a1f29; --tenue: #5d6677; --tenue2: #8b93a3;
    --accento: #2f6fe4; --accento2: #245bc2; --accentoT: rgba(47,111,228,.10);
    --verde: #1f9d3a; --rosso: #d93a32; --giallo: #b7801a;
    --term: #0d1117; --termTesto: #d7dce5;
    --ombra: 0 1px 2px rgba(16,24,40,.06), 0 4px 14px rgba(16,24,40,.06);
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  html, body { height: 100%; margin: 0; }
  body { background: var(--sfondo); color: var(--testo); font: 14px/1.5 "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, Ubuntu, "Helvetica Neue", sans-serif;
         display: flex; flex-direction: column; -webkit-font-smoothing: antialiased; }
  svg.i { width: 16px; height: 16px; flex: none; stroke: currentColor; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; vertical-align: -3px; }
  ::-webkit-scrollbar { width: 10px; height: 10px; } ::-webkit-scrollbar-thumb { background: var(--bordo2); border-radius: 10px; border: 2px solid transparent; background-clip: padding-box; }
  ::-webkit-scrollbar-track { background: transparent; }

  /* ---------------------------------------------------------------- barra in alto */
  header { display: flex; align-items: center; gap: 18px; height: 56px; padding: 0 18px; border-bottom: 1px solid var(--bordo); background: var(--pannello); flex: none; }
  .marchio { display: flex; align-items: center; gap: 10px; flex: none; }
  .logo { width: 28px; height: 28px; border-radius: 8px; background: linear-gradient(135deg, #6c9bff, #3d6fdc); display: grid; place-items: center; box-shadow: 0 2px 8px rgba(61,111,220,.35); }
  .logo svg { width: 16px; height: 16px; stroke: #fff; stroke-width: 2.6; fill: none; stroke-linecap: round; stroke-linejoin: round; }
  .marchio b { font-size: 15.5px; font-weight: 650; letter-spacing: -.1px; }
  .ver { font-size: 11px; color: var(--tenue); border: 1px solid var(--bordo); border-radius: 999px; padding: 1px 7px; font-variant-numeric: tabular-nums; }
  nav { display: flex; background: var(--pannello2); border: 1px solid var(--bordo); border-radius: 9px; padding: 3px; gap: 2px; flex: none; }
  nav button { border: none; background: none; color: var(--tenue); padding: 5px 12px; border-radius: 6px; display: flex; align-items: center; gap: 7px; font-weight: 550; }
  nav button:hover { color: var(--testo); border: none; }
  nav button.att { background: var(--pannello); color: var(--testo); box-shadow: var(--ombra); }
  #uso { display: flex; align-items: center; gap: 8px; margin-left: auto; flex-wrap: wrap; justify-content: flex-end; min-width: 0; }
  .metro { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--tenue); padding: 3px 0; white-space: nowrap; }
  .metro + .metro { padding-left: 12px; border-left: 1px solid var(--bordo); }
  .metro b { color: var(--testo); font-weight: 600; font-variant-numeric: tabular-nums; }
  .metro .bar { width: 56px; height: 5px; border-radius: 3px; background: var(--pannello3); overflow: hidden; }
  .metro .bar i { display: block; height: 100%; width: 0; background: var(--verde); transition: width .5s, background .5s; }
  .icona { background: none; border: 1px solid transparent; color: var(--tenue); padding: 6px; border-radius: 8px; display: grid; place-items: center; flex: none; }
  .icona:hover { color: var(--testo); background: var(--pannello2); border-color: var(--bordo); }

  /* ---------------------------------------------------------------- comandi */
  label { display: block; font-size: 12.5px; color: var(--tenue); margin: 10px 0 4px; font-weight: 500; }
  input[type=text], select, textarea { width: 100%; background: var(--pannello2); color: var(--testo); border: 1px solid var(--bordo); border-radius: 8px; padding: 7px 10px; font: inherit;
                                       transition: border-color .15s, box-shadow .15s; }
  input[type=text]:hover, select:hover, textarea:hover { border-color: var(--bordo2); }
  input[type=text]:focus, select:focus, textarea:focus { outline: none; border-color: var(--accento); box-shadow: 0 0 0 3px var(--accentoT); }
  input[type=checkbox] { accent-color: var(--accento); width: 15px; height: 15px; margin: 0; flex: none; }
  button { background: var(--pannello2); color: var(--testo); border: 1px solid var(--bordo); border-radius: 8px; padding: 7px 13px; font: inherit; font-weight: 550; cursor: pointer;
           display: inline-flex; align-items: center; justify-content: center; gap: 7px; transition: background .15s, border-color .15s, color .15s; }
  button:hover { border-color: var(--bordo2); background: var(--pannello3); }
  button:focus-visible, .prog:focus-visible, .scheda:focus-visible { outline: 2px solid var(--accento); outline-offset: 2px; }
  button.primario { background: var(--accento); border-color: var(--accento); color: #fff; }
  button.primario:hover { background: var(--accento2); border-color: var(--accento2); }
  button.pericolo { color: var(--rosso); }
  button.pericolo:hover { border-color: var(--rosso); background: rgba(240,84,76,.08); }
  button:disabled, button:disabled:hover { opacity: .45; cursor: default; background: var(--pannello2); border-color: var(--bordo); }
  button.primario:disabled, button.primario:disabled:hover { background: var(--accento); border-color: var(--accento); }
  .riga { display: flex; gap: 8px; align-items: center; }
  .riga > * { flex: 1; }
  .flag { display: flex; gap: 9px; align-items: center; margin: 8px 0; font-size: 13.5px; color: var(--testo); cursor: pointer; font-weight: 400; }
  .avviso { color: var(--giallo); } .errore { color: var(--rosso); } .ok { color: var(--verde); }
  .nota { font-size: 12.5px; color: var(--tenue); margin-top: 8px; }

  /* ---------------------------------------------------------------- colonna di sinistra */
  main { flex: 1; display: grid; grid-template-columns: 400px 1fr; min-height: 0; }
  #sx { overflow-y: auto; padding: 16px; border-right: 1px solid var(--bordo); display: flex; flex-direction: column; gap: 14px; background: var(--sfondo); }
  .card { background: var(--pannello); border: 1px solid var(--bordo); border-radius: var(--r); padding: 14px 16px 16px; box-shadow: var(--ombra); }
  .card h2 { display: flex; align-items: center; gap: 9px; font-size: 13.5px; margin: 0 0 10px; font-weight: 650; letter-spacing: -.05px; }
  .card h2 .num { width: 20px; height: 20px; border-radius: 50%; background: var(--accentoT); color: var(--accento); font-size: 11.5px; font-weight: 700; display: grid; place-items: center; }
  .card h2 .agg { margin-left: auto; font-weight: 400; font-size: 12px; color: var(--tenue); }
  .info { font-size: 13px; background: var(--pannello2); border: 1px solid var(--bordo); border-radius: 8px; padding: 9px 11px; margin-top: 12px;
          display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; }
  .info.vuota { display: block; color: var(--tenue); }
  .info .k { color: var(--tenue); }
  .info .tutta { grid-column: 1 / -1; }
  .gruppo { font-size: 11px; color: var(--tenue2); margin: 14px 0 6px; font-weight: 650; text-transform: uppercase; letter-spacing: .7px; }
  .gruppo:first-child { margin-top: 2px; }
  .prog { border: 1px solid var(--bordo); border-radius: 8px; padding: 8px 11px; margin-bottom: 6px; cursor: pointer; background: var(--pannello); transition: border-color .15s, background .15s; }
  .prog:hover { border-color: var(--bordo2); background: var(--pannello2); }
  .prog.sel { border-color: var(--accento); background: var(--accentoT); }
  .prog .t { display: flex; justify-content: space-between; gap: 8px; align-items: center; }
  .prog .n { font-weight: 600; font-size: 13.5px; }
  .prog .d { font-size: 12.5px; color: var(--tenue); margin-top: 1px; line-height: 1.4; }
  .prog.no { opacity: .5; }
  .badge { font-size: 11px; font-weight: 550; border-radius: 999px; padding: 1px 8px; white-space: nowrap; }
  .badge.si { background: rgba(63,185,80,.14); color: var(--verde); }
  .badge.no { background: var(--pannello3); color: var(--tenue); }
  .badge.manca { background: rgba(240,84,76,.13); color: var(--rosso); }
  #avvia { width: 100%; padding: 9px 14px; font-size: 14px; margin-top: 14px; }

  /* ---------------------------------------------------------------- colonna di destra: schede e terminale */
  #dx { display: flex; flex-direction: column; min-width: 0; min-height: 0; background: var(--sfondo); padding: 16px 16px 16px 16px; gap: 0; }
  .console { flex: 1; display: flex; flex-direction: column; min-height: 0; border: 1px solid var(--bordo); border-radius: var(--r); overflow: hidden; background: var(--pannello); box-shadow: var(--ombra); }
  #schede { display: flex; gap: 2px; padding: 6px 8px; border-bottom: 1px solid var(--bordo); overflow-x: auto; background: var(--pannello); min-height: 46px; align-items: center; flex: none; }
  #schede:empty::before { content: "Nessun programma avviato"; } html[lang=en] #schede:empty::before { content: "No program started"; } #schede:empty::before { color: var(--tenue2); font-size: 12.5px; padding: 0 6px; }
  .scheda { display: flex; align-items: center; gap: 8px; padding: 6px 8px 6px 11px; border-radius: 7px; cursor: pointer; white-space: nowrap; font-size: 13px; color: var(--tenue);
            border: 1px solid transparent; transition: background .15s, color .15s; }
  .scheda:hover { background: var(--pannello2); color: var(--testo); }
  .scheda.att { color: var(--testo); background: var(--pannello2); border-color: var(--bordo); }
  .punto { width: 7px; height: 7px; border-radius: 50%; background: var(--verde); flex: none; box-shadow: 0 0 0 3px rgba(63,185,80,.18); }
  .punto.fine { background: var(--tenue2); box-shadow: none; } .punto.err { background: var(--rosso); box-shadow: 0 0 0 3px rgba(240,84,76,.18); }
  .x { color: var(--tenue2); width: 18px; height: 18px; border-radius: 5px; display: grid; place-items: center; font-size: 11px; }
  .x:hover { color: var(--rosso); background: rgba(240,84,76,.12); }
  #terminale { flex: 1; margin: 0; padding: 14px 18px; overflow: auto; background: var(--term); color: var(--termTesto);
               font: 13px/1.55 "Cascadia Mono", "Cascadia Code", ui-monospace, Consolas, "DejaVu Sans Mono", Menlo, monospace; white-space: pre-wrap; word-break: break-word; }
  #vuoto { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; color: var(--tenue); text-align: center; padding: 30px; gap: 6px; }
  #vuoto .tondo { width: 52px; height: 52px; border-radius: 14px; background: var(--accentoT); color: var(--accento); display: grid; place-items: center; margin-bottom: 8px; }
  #vuoto .tondo svg { width: 24px; height: 24px; }
  #vuoto h3 { margin: 0; color: var(--testo); font-size: 15px; font-weight: 650; }
  #vuoto ol { text-align: left; margin: 10px 0 0; padding-left: 20px; font-size: 13px; line-height: 1.8; }
  #barra { display: flex; gap: 8px; padding: 10px; border-top: 1px solid var(--bordo); background: var(--pannello); align-items: stretch; flex: none; }
  #barra textarea { flex: 1; resize: none; height: 42px; padding: 10px 12px; }
  #msg:empty { display: none; }

  /* ---------------------------------------------------------------- barra in basso */
  footer { display: flex; align-items: center; gap: 8px; height: 32px; padding: 0 18px; border-top: 1px solid var(--bordo); background: var(--pannello); font-size: 12px; color: var(--tenue);
           flex: none; overflow: hidden; white-space: nowrap; }
  footer .sep { width: 1px; height: 14px; background: var(--bordo); margin: 0 4px; }
  footer b { color: var(--testo); font-weight: 600; }
  .chip { display: inline-flex; align-items: center; gap: 6px; }
  #cRad { margin-left: auto; overflow: hidden; text-overflow: ellipsis; direction: rtl; max-width: 45%; }
  .sicuro { display: inline-flex; align-items: center; gap: 5px; }

  /* ---------------------------------------------------------------- monitor */
  #monitor { flex: 1; overflow: auto; padding: 18px; display: none; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; align-content: start; }
  .titoloMon { grid-column: 1 / -1; display: flex; align-items: baseline; gap: 10px; margin: 4px 2px -2px; }
  .titoloMon h2 { margin: 0; font-size: 13px; font-weight: 650; text-transform: uppercase; letter-spacing: .7px; color: var(--tenue); }
  .titoloMon span { font-size: 12px; color: var(--tenue2); }
  .mc { background: var(--pannello); border: 1px solid var(--bordo); border-radius: var(--r); padding: 14px 16px 12px; display: flex; flex-direction: column; min-height: 156px; box-shadow: var(--ombra); }
  .mc .tt { font-size: 12.5px; color: var(--tenue); display: flex; align-items: center; gap: 7px; margin-bottom: 8px; font-weight: 550; }
  .mc .mv { font-size: 28px; font-weight: 650; letter-spacing: -.6px; font-variant-numeric: tabular-nums; line-height: 1.15; }
  .mc .mu { font-size: 13px; color: var(--tenue); font-weight: 500; margin-left: 4px; letter-spacing: 0; }
  .mc .ms { font-size: 12px; color: var(--tenue); margin-top: 3px; min-height: 16px; }
  .mc canvas { width: 100%; height: 46px; margin-top: auto; display: block; }
  .mc .due { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
  .mc .dx { text-align: right; }
  .mc .righe2 { font-size: 12.5px; margin-top: 8px; display: grid; grid-template-columns: 1fr auto; gap: 4px 10px; }
  .mc .righe2 span:nth-child(odd) { color: var(--tenue); }
  .mc .righe2 span:nth-child(even) { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
  .mc input { width: 72px; padding: 2px 7px; font-size: 12px; border-radius: 6px; }
  .mc.tutta { grid-column: 1 / -1; }
  #mNome { font-weight: 650; font-size: 15px; word-break: break-all; }
  #mTab { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
  #mTab th { text-align: left; font-size: 11px; color: var(--tenue); font-weight: 650; letter-spacing: .6px; text-transform: uppercase; padding: 7px 8px; border-bottom: 1px solid var(--bordo); }
  #mTab td { padding: 8px; border-bottom: 1px solid var(--bordo); }
  #mTab tbody tr:hover { background: var(--pannello2); }
  #mTab tbody:empty::after { content: "Nessuna richiesta"; } html[lang=en] #mTab tbody:empty::after { content: "No requests"; } #mTab tbody:empty::after { display: block; padding: 14px 8px; color: var(--tenue2); }
  #mTab th:not(:first-child):not(:nth-child(2)), #mTab td:not(:first-child):not(:nth-child(2)) { text-align: right; }
  .st { display: inline-flex; align-items: center; gap: 6px; background: var(--pannello2); border: 1px solid var(--bordo); border-radius: 999px; padding: 0 9px; font-size: 12px; }
  .st i { width: 7px; height: 7px; border-radius: 50%; background: var(--tenue); display: inline-block; }
  .st.ok i { background: var(--verde); } .st.vai i { background: var(--accento); } .st.err i { background: var(--rosso); } .st.str i { background: var(--giallo); }
  #cArco[stroke-dasharray^="0 "] { opacity: 0; }   /* contesto vuoto: niente puntino */
  .ciambella { display: flex; align-items: center; justify-content: center; flex: 1; position: relative; }
  .ciambella .c { position: absolute; text-align: center; }
  .ciambella .c b { font-size: 22px; display: block; font-weight: 650; font-variant-numeric: tabular-nums; }
  .ciambella .c span { font-size: 11.5px; color: var(--tenue); font-variant-numeric: tabular-nums; }

  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; grid-template-rows: auto 1fr; overflow: auto; }
    #sx { border-right: none; border-bottom: 1px solid var(--bordo); overflow: visible; }
    #dx { min-height: 480px; }
    #uso .metro:nth-child(n+3) { display: none; }
  }
</style>
</head>
<body>
<header>
  <div class="marchio">
    <div class="logo"><svg viewBox="0 0 16 16"><path d="M4 4h8L4 12h8"/></svg></div>
    <b>inverenza-z</b><span class="ver" id="ver"></span>
  </div>
  <nav>
    <button id="navProg" class="att"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M13 15h4"/></svg>Programmi</button>
    <button id="btnMon" title="consumi, velocità del modello e richieste"><svg class="i" viewBox="0 0 24 24"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>Monitor</button>
  </nav>
  <div id="uso" title="consumo attuale di tutto il PC, aggiornato ogni 2 secondi">
    <span class="metro" id="uCpu">CPU …</span><span class="metro" id="uRam">RAM …</span>
  </div>
  <button class="icona" id="lingua" title="lingua / language" style="font-size:12px;font-weight:600;min-width:30px">EN</button>
  <button class="icona" id="tema" title="tema chiaro / scuro">
    <svg class="i" id="iLuna" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
    <svg class="i" id="iSole" viewBox="0 0 24 24" style="display:none"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
  </button>
</header>
<main>
  <section id="sx">
    <div class="card">
      <h2><span class="num">1</span>Modello</h2>
      <div class="riga"><select id="lista"></select>
        <button id="aggiorna" style="flex:none;padding:7px 9px" title="cerca di nuovo i modelli"><svg class="i" viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7"/></svg></button></div>
      <label for="file">Percorso del file (anche fuori dalla cartella)</label>
      <input type="text" id="file" placeholder="…/modello.gguf  oppure  …-00001-of-00003.ggufz" spellcheck="false">
      <div class="info vuota" id="info">Scegli un modello dall'elenco o scrivi il percorso.</div>
    </div>
    <div class="card">
      <h2><span class="num">2</span>Programma</h2>
      <div id="programmi"></div>
    </div>
    <div class="card">
      <h2><span class="num">3</span>Opzioni</h2>
      <div id="opzioni"><span class="nota">Scegli un programma.</span></div>
      <button class="primario" id="avvia" disabled><svg class="i" viewBox="0 0 24 24"><path d="M7 4.5v15l12-7.5z" fill="currentColor"/></svg>Avvia</button>
      <div class="nota" id="msg"></div>
    </div>
  </section>
  <section id="dx">
    <div class="console">
      <div id="schede"></div>
      <div id="vuoto">
        <div class="tondo"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M13 15h4"/></svg></div>
        <h3>Nessun programma in esecuzione</h3>
        <div>Qui compare quello che scrive il programma avviato.</div>
        <ol id="passi"><li>scegli un modello</li><li>scegli il programma e le opzioni</li><li>premi <b>Avvia</b>: per le chat la domanda si scrive in basso</li></ol>
      </div>
      <pre id="terminale" hidden></pre>
      <div id="barra" hidden>
        <textarea id="domanda" placeholder="Scrivi la domanda e premi Invio (Maiusc+Invio per andare a capo)"></textarea>
        <button class="primario" id="invia"><svg class="i" viewBox="0 0 24 24"><path d="M4 12l16-8-6 16-2.5-6.5z"/></svg>Invia</button>
        <button class="pericolo" id="ferma"><svg class="i" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>Ferma</button>
      </div>
    </div>
  </section>
</main>
<section id="monitor">
  <div class="titoloMon"><h2>Modello</h2><span>GgufServer sulla porta indicata</span></div>
  <div class="mc">
    <div class="tt"><svg class="i" viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>Modello
      <span style="margin-left:auto;display:flex;align-items:center;gap:6px">porta <input id="mPorta" type="text"></span></div>
    <div id="mNome">—</div>
    <div class="ms" id="mSotto">nessun GgufServer collegato</div>
    <div class="righe2" id="mRighe"></div>
  </div>
  <div class="mc">
    <div class="tt"><svg class="i" viewBox="0 0 24 24"><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></svg>Velocità</div>
    <div class="due"><div><div class="mv" id="vDec">—<span class="mu">t/s</span></div><div class="ms">scrittura ora</div></div>
      <div class="dx"><div class="mv" id="vPre">—<span class="mu">t/s</span></div><div class="ms">lettura di questa richiesta</div></div></div>
    <div class="due ms"><span id="vDecMm"></span><span id="vPreMm"></span></div>
    <canvas id="gVel"></canvas>
  </div>
  <div class="mc">
    <div class="tt"><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>Contesto occupato</div>
    <div class="ciambella"><svg width="124" height="124" viewBox="0 0 130 130"><circle cx="65" cy="65" r="52" fill="none" stroke="var(--pannello3)" stroke-width="11"/>
      <circle id="cArco" cx="65" cy="65" r="52" fill="none" stroke="var(--accento)" stroke-width="11" stroke-linecap="round" stroke-dasharray="0 999" transform="rotate(-90 65 65)"/></svg>
      <div class="c"><b id="cPerc">—</b><span id="cTok"></span></div></div>
    <div class="ms" id="cFase" style="text-align:center"></div>
  </div>
  <div class="titoloMon gpuc"><h2>GPU</h2><span>letta con nvidia-smi</span></div>
  <div class="mc gpuc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="6" width="18" height="12" rx="2"/><circle cx="9" cy="12" r="2.5"/><circle cx="16" cy="12" r="2.5"/></svg>Uso GPU</div><div class="mv" id="vGpu">—</div><div class="ms" id="sGpu"></div><canvas id="gGpu"></canvas></div>
  <div class="mc gpuc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><rect x="4" y="7" width="16" height="10" rx="1.5"/><path d="M8 7V4M12 7V4M16 7V4M8 20v-3M12 20v-3M16 20v-3"/></svg>VRAM</div><div class="mv" id="vVram">—</div><div class="ms" id="sVram"></div><canvas id="gVram"></canvas></div>
  <div class="mc gpuc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><path d="M14 14.8V5a2 2 0 1 0-4 0v9.8a4 4 0 1 0 4 0z"/></svg>Temperatura GPU</div><div class="mv" id="vTemp">—</div><div class="ms" id="sTemp"></div><canvas id="gTemp"></canvas></div>
  <div class="mc gpuc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><path d="M9 2v6M15 2v6M6 8h12v4a6 6 0 0 1-12 0zM12 18v4"/></svg>Consumo GPU</div><div class="mv" id="vW">—</div><div class="ms" id="sW"></div><canvas id="gW"></canvas></div>
  <div class="mc gpuc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/></svg>PCIe</div><div class="mv" id="vPcie">—</div><div class="ms" id="sPcie"></div><canvas id="gPcie"></canvas></div>
  <div class="titoloMon"><h2>Questo PC</h2><span>aggiornato ogni secondo</span></div>
  <div class="mc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>CPU</div><div class="mv" id="vCpu">—</div><div class="ms" id="sCpu"></div><canvas id="gCpu"></canvas></div>
  <div class="mc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="10" rx="1.5"/><path d="M7 11v2M11 11v2M15 11v2M7 17v3M17 17v3"/></svg>RAM</div><div class="mv" id="vRam">—</div><div class="ms" id="sRam"></div><canvas id="gRam"></canvas></div>
  <div class="mc"><div class="tt"><svg class="i" viewBox="0 0 24 24"><ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg>Disco</div><div class="mv" id="vDisco">—</div><div class="ms" id="sDisco"></div><canvas id="gDisco"></canvas></div>
  <div class="titoloMon"><h2>Richieste recenti</h2><span>le ultime arrivate al server, senza il testo delle conversazioni</span></div>
  <div class="mc tutta" style="min-height:0">
    <table id="mTab"><thead><tr><th>Ora</th><th>Stato</th><th>Prompt</th><th>Riusati</th><th>Risposta</th><th>Strumenti</th><th>Lettura t/s</th><th>Scrittura t/s</th><th>Durata</th></tr></thead><tbody></tbody></table>
  </div>
</section>
<footer>
  <span class="chip" id="cSo">…</span><span class="sep"></span>
  <span class="chip" id="cCpu">…</span><span class="sep"></span>
  <span class="chip" id="cRam">…</span><span class="sep"></span>
  <span class="chip" id="cGpu">…</span><span class="sep"></span>
  <span class="sicuro" title="la pagina risponde solo a questo PC e solo con un gettone segreto creato a ogni avvio">
    <svg class="i" viewBox="0 0 24 24" style="width:13px;height:13px"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>solo questo PC</span>
  <span class="chip" id="cRad" title="cartella dei programmi e dei modelli">…</span>
</footer>
<script>
const TOKEN = "__TOKEN__";
const $ = id => document.getElementById(id);
async function api(path, corpo) {
  const r = await fetch(path, corpo === undefined ? { headers: { "X-Token": TOKEN } }
    : { method: "POST", headers: { "X-Token": TOKEN, "Content-Type": "application/json" }, body: JSON.stringify(corpo) });
  return r.json();
}
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// ---------------------------------------------------------------- lingua: italiano / inglese (si ricorda la scelta)
// I testi sono scritti in italiano; in inglese si cercano qui. Una frase che manca resta in italiano.
// Quello che scrivono i programmi avviati (chat, compressione...) resta nella loro lingua.
const LINGUA = localStorage.getItem("lingua") || (/^it\b/i.test(navigator.language || "") ? "it" : "en");
const EN = {
  // intestazione, schede, piede
  "Programmi": "Programs", "consumi, velocità del modello e richieste": "usage, model speed and requests",
  "consumo attuale di tutto il PC, aggiornato ogni 2 secondi": "current usage of the whole PC, updated every 2 seconds",
  "tema chiaro / scuro": "light / dark theme", "solo questo PC": "this PC only",
  "la pagina risponde solo a questo PC e solo con un gettone segreto creato a ogni avvio": "the page answers only this PC, and only with a secret token made at every start",
  "cartella dei programmi e dei modelli": "folder of the programs and models",
  // colonna di sinistra
  "Modello": "Model", "Programma": "Program", "Opzioni": "Options", "Avvia": "Start", "cerca di nuovo i modelli": "look for models again",
  "Percorso del file (anche fuori dalla cartella)": "File path (also outside the folder)",
  "…/modello.gguf  oppure  …-00001-of-00003.ggufz": "…/model.gguf  or  …-00001-of-00003.ggufz",
  "Scegli un modello dall'elenco o scrivi il percorso.": "Pick a model from the list or type its path.",
  "Scegli un programma.": "Pick a program.", "Nessuna opzione.": "No options.",
  "Crea chiave": "Create key", "Copia": "Copy", "Copiata": "Copied",
  "La stessa chiave va messa nel programma che usa il server (per esempio pi, come apiKey).": "Put the same key in the program that uses the server (for example pi, as apiKey).",
  // console
  "Nessun programma in esecuzione": "No program running", "Qui compare quello che scrive il programma avviato.": "What the started program writes appears here.",
  "Scrivi la domanda e premi Invio (Maiusc+Invio per andare a capo)": "Type the question and press Enter (Shift+Enter for a new line)",
  "Programma terminato": "Program ended", "Questo programma non fa domande": "This program asks no questions",
  "Invia": "Send", "Ferma": "Stop", "chiudi": "close",
  "Il programma è ancora in funzione: fermarlo e chiudere la scheda?": "The program is still running: stop it and close the tab?",
  // monitor
  "GgufServer sulla porta indicata": "GgufServer on the given port", "porta": "port", "nessun GgufServer collegato": "no GgufServer connected",
  "nessun GgufServer": "no GgufServer", "Velocità": "Speed", "scrittura ora": "writing now", "lettura di questa richiesta": "reading of this request",
  "Contesto occupato": "Context used", "letta con nvidia-smi": "read with nvidia-smi", "Uso GPU": "GPU use", "Temperatura GPU": "GPU temperature",
  "Consumo GPU": "GPU power", "Questo PC": "This PC", "aggiornato ogni secondo": "updated every second", "Disco": "Disk",
  "Richieste recenti": "Recent requests", "le ultime arrivate al server, senza il testo delle conversazioni": "the latest ones the server got, without the text of the conversations",
  "Ora": "Time", "Stato": "State", "Riusati": "Reused", "Risposta": "Answer", "Strumenti": "Tools", "Lettura t/s": "Read t/s", "Scrittura t/s": "Write t/s", "Durata": "Time taken",
  "Scrittura media": "Average writing", "Lettura media": "Average reading", "Per richiesta": "Per request", "Prompt riusato": "Prompt reused", "Dalle": "Since",
  "richieste": "requests", "contesto": "context", "libera": "free", "lettura · scrittura": "read · write", "ventola": "fan", "limite": "limit", "media": "average",
  "di": "of", "traffico non disponibile": "traffic not available", "verso la GPU": "to the GPU", "dalla GPU": "from the GPU",
  "sta leggendo:": "reading:", "sta scrivendo:": "writing:", "pronto": "ready", "in coda": "queued",
  "fatta": "done", "in corso": "running", "errore": "error", "interrotta": "stopped",
  // modello e programmi
  "modelli trovati": "models found", "parti": "parts", "Nome": "Name", "Architettura": "Architecture", "strati": "layers", "Formato": "Format",
  "compresso .ggufz": "compressed .ggufz", "Dimensione": "Size", "in": "in", "Mancano:": "Missing:", "sì": "yes", "no": "no",
  "non trovato": "not found", "adatto": "suitable", "decomprimi o verifica": "decompress or verify", "comprimi": "compress", "decomprimi": "decompress", "verifica": "verify",
  "serve un BF16": "needs a BF16", "serve un .gguf BF16": "needs a BF16 .gguf", "è per": "it is for", "non legge i .ggufz": "does not read .ggufz",
  "serve BF16 o .ggufz": "needs BF16 or .ggufz", "non legge i modelli divisi": "does not read split models",
  "Programma non trovato: copia la sua cartella": "Program not found: copy its folder", "dentro": "into",
  "Su questo PC non c'è una GPU NVIDIA: il programma andrà solo sulla CPU.": "This PC has no NVIDIA GPU: the program will run on the CPU only.",
  // catalogo (web/Program.cs)
  "Chat su CPU": "Chat on CPU", "Chat su GPU": "Chat on GPU", "Server API": "API server",
  "Qwen3 in BF16 o compresso .ggufz.": "Qwen3 in BF16 or compressed .ggufz.",
  "Qwen3 anche quantizzato (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 e .ggufz.": "Qwen3 also quantized (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 and .ggufz.",
  "Qwen3.5 / 3.6 / 3.8 (anche divisi in parti), BF16, .ggufz, quantizzati.": "Qwen3.5 / 3.6 / 3.8 (also split in parts), BF16, .ggufz, quantized.",
  "Qwen4-35B-A3B in .gguf (Q8_0, BF16...): legge dal disco solo quello che serve. Non legge i .ggufz.": "Qwen4-35B-A3B in .gguf (Q8_0, BF16...): reads from disk only what it needs. Does not read .ggufz.",
  "Qwen3 BF16 o .ggufz tutto in VRAM (NVIDIA).": "Qwen3 BF16 or .ggufz all in VRAM (NVIDIA).",
  "Qwen3 quantizzato (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 o .ggufz tutto in VRAM (NVIDIA o Mac).": "Qwen3 quantized (Q4_K, Q5_K, Q6_K, Q8_0, F16), BF16 or .ggufz all in VRAM (NVIDIA or Mac).",
  "Qwen3.5 / 3.6 / 3.8: pesi in VRAM finché c'è posto, il resto sulla CPU.": "Qwen3.5 / 3.6 / 3.8: weights in VRAM while there is room, the rest on the CPU.",
  "Qwen4-35B-A3B con parti .ggufz: GPU + esperti in RAM + n-grammi dal disco. Senza GPU va su CPU da solo.": "Qwen4-35B-A3B with .ggufz parts: GPU + experts in RAM + n-grams from disk. Without a GPU it runs on the CPU by itself.",
  "Server compatibile OpenAI / llama-server: altri programmi usano il modello su http://127.0.0.1:PORTA/v1. Sceglie da solo il motore (Qwen3, Qwen3.5-3.8, Qwen4; GPU se c'è).": "OpenAI / llama-server compatible server: other programs use the model at http://127.0.0.1:PORT/v1. It picks the engine by itself (Qwen3, Qwen3.5-3.8, Qwen4; GPU if there is one).",
  "Comprime senza perdita un .gguf BF16 in .ggufz (anche tensori oltre 2 GB: Qwen3.8, Qwen4), decomprime, verifica.": "Compresses a BF16 .gguf into .ggufz without loss (also tensors over 2 GB: Qwen3.8, Qwen4), decompresses, verifies.",
  "Analisi: quanto si comprime senza perdita un .gguf BF16.": "Analysis: how much a BF16 .gguf compresses without loss.",
  "Token massimi della risposta": "Max tokens of the answer", "Temperatura (0 = sempre uguale)": "Temperature (0 = always the same)",
  "Contesto (token, vuoto = automatico in base alla memoria del PC)": "Context (tokens, empty = automatic from the PC memory)",
  "Ragionamento (pensa prima di rispondere)": "Reasoning (thinks before answering)", "Misura velocità (--bench) ed esci": "Measure speed (--bench) and exit",
  "Solo CPU (non usare la GPU)": "CPU only (do not use the GPU)", "VRAM massima da usare (GB, vuoto = tutta)": "Max VRAM to use (GB, empty = all)",
  "Controlla GPU contro CPU ed esci": "Check GPU against CPU and exit", "Prova anche se la RAM sembra poca": "Try even if RAM looks too small",
  "Modo misto (non tutto sulla GPU, come prima)": "Mixed mode (not all on the GPU, as before)",
  "File tabella n-grammi a parte (solo se richiesto)": "Separate n-gram table file (only if asked)",
  "Prova i kernel GPU senza modello (--provagpu)": "Test the GPU kernels without a model (--provagpu)", "Attenzione sulla CPU": "Attention on the CPU",
  "Porta": "Port", "Accetta anche dagli altri PC della rete (--rete)": "Accept also from the other PCs on the network (--rete)",
  "Chiave API (vuoto = nessuna)": "API key (empty = none)", "Token massimi di default per risposta": "Default max tokens per answer",
  "Temperatura di default": "Default temperature",
  "Contro le ripetizioni: presence_penalty (vuoto = 0, spenta; Qwen consiglia 1.5)": "Against repetition: presence_penalty (empty = 0, off; Qwen suggests 1.5)",
  "Blocca la chiamata a uno strumento ripetuta uguale per N volte di fila (vuoto = spento; per esempio 3)": "Block a tool call repeated the same N times in a row (empty = off; for example 3)",
  "Azione": "Action", "File originale .gguf (solo per verifica)": "Original .gguf file (only for verify)",
  // messaggi del programma GgufWeb
  "programma sconosciuto": "unknown program", "scegli prima un modello": "pick a model first", "accesso negato": "access denied",
  "lavoro non trovato": "job not found",
};
const EN_RE = [
  [/^file non trovato: (.*)$/s, (m, f) => "file not found: " + f],
  [/^(.*): '(.*)' non è un numero$/s, (m, a, v) => t(a) + ": '" + v + "' is not a number"],
  [/^(.*): file non trovato: (.*)$/s, (m, a, f) => t(a) + ": file not found: " + f],
  [/^(\S+) non trovato: copia la cartella (\S+) dentro (.*)$/s, (m, p, c, d) => p + " not found: copy the folder " + c + " into " + d],
  [/^nessun GgufServer sulla porta (\S+) \(o è una versione vecchia senza \/stato\)$/s, (m, n) => "no GgufServer on port " + n + " (or an old version without /stato)"],
  [/^per la verifica indica il file \.gguf originale \(non trovato: (.*)\)$/s, (m, f) => "for verify give the original .gguf file (not found: " + f + ")"],
  [/^non riesco ad avviare il programma: (.*)$/s, (m, e) => "cannot start the program: " + e.replace(" (dotnet è installato?)", " (is dotnet installed?)")],
];
function t(x) {
  if (LINGUA !== "en" || x == null) return x;
  const s = String(x);
  if (EN[s] !== undefined) return EN[s];
  for (const [r, f] of EN_RE) if (r.test(s)) return s.replace(r, f);
  return s;
}
// titolo di una scheda: "GgufZip comprimi · file", "GgufChatGPU · prova GPU"
const tTitolo = x => LINGUA !== "en" ? x : String(x).replace(" · prova GPU", " · GPU test").replace(/^(\S+) (comprimi|decomprimi|verifica) /, (m, p, a) => p + " " + t(a) + " ");
function traduciPagina() {
  $("lingua").textContent = LINGUA === "en" ? "IT" : "EN";
  $("lingua").onclick = () => { localStorage.setItem("lingua", LINGUA === "en" ? "it" : "en"); location.reload(); };
  if (LINGUA !== "en") return;
  document.documentElement.lang = "en";
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = w.nextNode());) { const x = n.nodeValue.trim(); if (x && EN[x] !== undefined) n.nodeValue = n.nodeValue.replace(x, EN[x]); }
  for (const e of document.querySelectorAll("[title],[placeholder]"))
    for (const a of ["title", "placeholder"]) { const v = e.getAttribute(a); if (v && EN[v] !== undefined) e.setAttribute(a, EN[v]); }
  $("passi").innerHTML = "<li>pick a model</li><li>pick the program and the options</li><li>press <b>Start</b>: for chats the question is typed at the bottom</li>";
}
traduciPagina();

let sistema = {}, programmi = [], info = null, scelto = localStorage.getItem("prog") || "", opzSalvate = JSON.parse(localStorage.getItem("opz") || "{}");

// ---------------------------------------------------------------- tema chiaro / scuro (si ricorda la scelta)
function applicaTema(t) {
  document.documentElement.dataset.tema = t;
  $("iLuna").style.display = t === "chiaro" ? "" : "none"; $("iSole").style.display = t === "chiaro" ? "none" : "";
}
applicaTema(localStorage.getItem("tema") || (matchMedia("(prefers-color-scheme: light)").matches ? "chiaro" : "scuro"));
$("tema").onclick = () => { const t = document.documentElement.dataset.tema === "chiaro" ? "scuro" : "chiaro"; localStorage.setItem("tema", t); applicaTema(t); };

// ---------------------------------------------------------------- avvio pagina
(async () => {
  sistema = await api("/api/sistema");
  if (sistema.versione) $("ver").textContent = "v" + sistema.versione; else $("ver").remove();
  $("cSo").innerHTML = "<b>" + esc(sistema.so) + "</b>";
  $("cCpu").innerHTML = "CPU <b>" + sistema.cpu + "</b> core";
  $("cRam").innerHTML = "RAM <b>" + sistema.ramGB + " GB</b>";
  $("cGpu").innerHTML = esc(sistema.gpuNome || "GPU NVIDIA") + " <b>" + t(sistema.gpu ? "sì" : "no") + "</b>";
  $("cRad").textContent = sistema.radice;
  programmi = await api("/api/programmi");
  await caricaModelli();
  const f = localStorage.getItem("file");
  if (f) { $("file").value = f; await leggiInfo(); }
  disegnaProgrammi(); disegnaOpzioni();
  await aggiornaLavori();
  setInterval(aggiornaLavori, 2000);
  aggiornaUso(); setInterval(aggiornaUso, 2000);
  if (location.hash === "#monitor") apriMonitor(true);
})();

// ---------------------------------------------------------------- monitor (pannello a riquadri)
const STORIA = 120, st = {};   // ultimi 120 valori di ogni grafico (uno al secondo)
let monAperto = false, monTimer = null, wSomma = 0, wN = 0;
function spingi(k, v) { (st[k] ||= []).push(v ?? null); if (st[k].length > STORIA) st[k].shift(); }
function grafico(id, k, col, max) {
  const c = $(id), d = st[k] || [], w = c.clientWidth, h = c.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!w || !h) return;
  if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const val = d.filter(x => x != null); if (val.length < 2) return;
  const m = max ?? (Math.max(...val) * 1.15 || 1), x = i => w * (i + STORIA - d.length) / (STORIA - 1), y = v => h - 2 - (h - 4) * Math.min(v, m) / m;
  g.beginPath(); let primo = -1;
  d.forEach((v, i) => { if (v == null) return; if (primo < 0) { primo = i; g.moveTo(x(i), y(v)); } else g.lineTo(x(i), y(v)); });
  g.strokeStyle = col; g.lineWidth = 1.6; g.lineJoin = "round"; g.stroke();
  g.lineTo(x(d.length - 1), h); g.lineTo(x(primo), h); g.closePath();
  const sf = g.createLinearGradient(0, 0, 0, h); sf.addColorStop(0, col + "38"); sf.addColorStop(1, col + "00"); g.fillStyle = sf; g.fill();
}
const n1 = v => v == null ? "—" : Number(v).toFixed(1), n0 = v => v == null ? "—" : Math.round(v).toLocaleString(LINGUA === "en" ? "en-US" : "it-IT");
const unita = (v, u) => v + '<span class="mu">' + u + "</span>";
function portaMonitor() {
  const p = $("mPorta").value.trim(); if (p) return p;
  return localStorage.getItem("portaMon") || "8081";
}
async function apriMonitor(si) {
  monAperto = si;
  document.querySelector("main").style.display = si ? "none" : "";
  $("monitor").style.display = si ? "grid" : "none";
  $("btnMon").classList.toggle("att", si); $("navProg").classList.toggle("att", !si);
  history.replaceState(null, "", si ? "#monitor" : location.pathname);   // l'indirizzo .../#monitor apre direttamente il monitor
  clearInterval(monTimer);
  if (si) {
    if (!$("mPorta").value) {
      // porta: quella dell'ultimo GgufServer avviato da qui e ancora acceso, altrimenti l'ultima usata
      const l = (await api("/api/lavori")).filter(x => x.porta && !x.finito).pop();
      $("mPorta").value = l ? l.porta : (localStorage.getItem("portaMon") || "8081");
    }
    aggiornaMonitor(); monTimer = setInterval(aggiornaMonitor, 1000);
  }
}
$("btnMon").onclick = () => apriMonitor(true);
$("navProg").onclick = () => apriMonitor(false);
$("mPorta").onchange = () => { localStorage.setItem("portaMon", $("mPorta").value.trim()); for (const k of ["dec", "pre"]) st[k] = []; };
async function aggiornaMonitor() {
  let m, s;
  try { [m, s] = await Promise.all([api("/api/monitor"), api("/api/server?porta=" + encodeURIComponent(portaMonitor()))]); } catch { return; }
  // ---- PC
  const g = (m.gpu || [])[0];
  spingi("cpu", m.cpu); spingi("ram", m.ramUsataGB); spingi("disco", m.discoLetturaMB);
  $("vCpu").innerHTML = m.cpu == null ? "—" : unita(Math.round(m.cpu), "%"); $("sCpu").textContent = m.thread + " thread";
  $("vRam").innerHTML = unita(gb(m.ramUsataGB), "/ " + gb(m.ramTotGB) + " GB"); $("sRam").textContent = t("libera") + " " + gb(m.ramTotGB - m.ramUsataGB) + " GB";
  $("vDisco").innerHTML = unita(n1(m.discoLetturaMB), "MB/s"); $("sDisco").textContent = t("lettura · scrittura") + " " + n1(m.discoScritturaMB) + " MB/s";
  spingi("gpu", g?.perc); spingi("vram", g?.usataGB); spingi("temp", g?.temp); spingi("w", g?.watt); spingi("pcie", g?.pcieVersoGpuMB);
  if (g) {
    $("vGpu").innerHTML = unita(Math.round(g.perc), "%"); $("sGpu").textContent = g.nome;
    $("vVram").innerHTML = unita(gb(g.usataGB), "/ " + gb(g.totGB) + " GB"); $("sVram").textContent = t("libera") + " " + gb(g.totGB - g.usataGB) + " GB";
    $("vTemp").innerHTML = g.temp == null ? "—" : unita(Math.round(g.temp), "°C"); $("sTemp").textContent = g.ventola == null ? "" : t("ventola") + " " + Math.round(g.ventola) + "%";
    if (g.watt != null) { wSomma += g.watt; wN++; }
    $("vW").innerHTML = g.watt == null ? "—" : unita(Math.round(g.watt), "W");
    $("sW").textContent = (g.wattMax != null ? t("limite") + " " + Math.round(g.wattMax) + " W · " : "") + (wN ? t("media") + " " + Math.round(wSomma / wN) + " W" : "");
    $("vPcie").innerHTML = g.pcieGen == null ? "—" : unita("Gen" + g.pcieGen, "x" + g.pcieLarg + " " + t("di") + " x" + g.pcieMax);
    $("sPcie").textContent = g.pcieVersoGpuMB == null ? t("traffico non disponibile") : t("verso la GPU") + " " + n0(g.pcieVersoGpuMB) + " MB/s · " + t("dalla GPU") + " " + n0(g.pcieDaGpuMB) + " MB/s";
  }
  // senza GPU NVIDIA leggibile (nvidia-smi) i riquadri della GPU spariscono
  document.querySelectorAll(".gpuc").forEach(e => e.style.display = g ? "" : "none");
  // ---- modello (GgufServer)
  const ok = s && !s.errore;
  if (!ok) {
    $("mNome").textContent = "—"; $("mSotto").textContent = t(s?.errore || "nessun GgufServer"); $("mRighe").innerHTML = "";
    $("vDec").innerHTML = unita("—", "t/s"); $("vPre").innerHTML = unita("—", "t/s"); $("vDecMm").textContent = ""; $("vPreMm").textContent = "";
    $("cPerc").textContent = "—"; $("cTok").textContent = ""; $("cFase").textContent = ""; $("cArco").setAttribute("stroke-dasharray", "0 999");
    document.querySelector("#mTab tbody").innerHTML = "";
  } else {
    const ult = (s.ultime || []).find(x => x.stato === "fatta" || x.stato === "strumenti");
    const dec = s.fase === "scrittura" ? s.scrittura.tps : ult?.scrittura, pre = s.fase === "lettura" ? s.lettura.tps : ult?.lettura;
    spingi("dec", s.fase === "scrittura" ? s.scrittura.tps : (s.fase === "lettura" ? null : 0));
    $("mNome").textContent = s.modello;
    $("mSotto").textContent = t("contesto") + " " + n0(s.ctx) + " · " + s.motore;
    $("mRighe").innerHTML = [["Scrittura media", n1(s.mediaScrittura) + " t/s"], ["Lettura media", n1(s.mediaLettura) + " t/s"],
      ["Per richiesta", n0(s.mediaIn) + " in · " + n0(s.mediaOut) + " out"], ["Prompt riusato", s.riuso + "%"],
      ["Dalle", s.avvio + " · " + s.richieste + " " + t("richieste")]].map(([a, b]) => "<span>" + t(a) + "</span><span>" + esc(b) + "</span>").join("");
    $("vDec").innerHTML = unita(n1(dec), "t/s"); $("vPre").innerHTML = unita(n0(pre), "t/s");
    $("vDecMm").textContent = s.maxScrittura ? "min " + n1(s.minScrittura) + " · max " + n1(s.maxScrittura) : "";
    $("vPreMm").textContent = s.maxLettura ? "min " + n0(s.minLettura) + " · max " + n0(s.maxLettura) : "";
    const perc = s.ctx ? 100 * s.occupati / s.ctx : 0, L = 2 * Math.PI * 52;
    $("cArco").setAttribute("stroke-dasharray", (L * perc / 100) + " " + L);
    $("cArco").setAttribute("stroke", perc >= 90 ? "var(--rosso)" : perc >= 70 ? "var(--giallo)" : "var(--accento)");
    $("cPerc").textContent = (perc < 10 ? perc.toFixed(1) : Math.round(perc)) + "%";
    $("cTok").textContent = n0(s.occupati) + " / " + n0(s.ctx);
    $("cFase").textContent = s.fase === "lettura" ? t("sta leggendo:") + " " + n0(s.lettura.fatti) + " / " + n0(s.lettura.tot) + " token"
      : s.fase === "scrittura" ? t("sta scrivendo:") + " " + n0(s.scrittura.fatti) + " token" : t("pronto") + (s.inCoda ? " · " + t("in coda") + " " + s.inCoda : "");
    const cls = { "fatta": "ok", "strumenti": "str", "in corso": "vai", "in coda": "", "errore": "err", "interrotta": "err" };
    document.querySelector("#mTab tbody").innerHTML = (s.ultime || []).map(x => {
      const vivo = x.stato === "in corso";
      return "<tr><td>" + x.ora + '</td><td><span class="st ' + (cls[x.stato] ?? "") + '"><i></i>' + esc(t(x.stato)) + "</span></td><td>" +
        (vivo ? "…" : n0(x.prompt)) + "</td><td>" + (vivo ? "…" : n0(x.riusati)) + "</td><td>" + (vivo ? n0(s.scrittura.fatti) : n0(x.uscita)) + "</td><td>" +
        (x.strumenti || "") + "</td><td>" + (vivo ? n0(s.lettura.tps) : n0(x.lettura)) + "</td><td>" + (vivo ? n1(s.scrittura.tps) : n1(x.scrittura)) +
        "</td><td>" + (vivo ? "…" : n1(x.secondi) + " s") + "</td></tr>";
    }).join("");
  }
  grafico("gVel", "dec", "#3fb950"); grafico("gGpu", "gpu", "#3fb950", 100); grafico("gVram", "vram", "#5b8def", g?.totGB);
  grafico("gTemp", "temp", "#d9a33a", 100); grafico("gW", "w", "#d9a33a", g?.wattMax); grafico("gPcie", "pcie", "#5b8def");
  grafico("gCpu", "cpu", "#3fb950", 100); grafico("gRam", "ram", "#5b8def", m.ramTotGB); grafico("gDisco", "disco", "#5b8def");
}

// ---------------------------------------------------------------- consumo CPU / RAM / VRAM
function metro(nome, perc, testo) {
  const p = Math.max(0, Math.min(100, perc ?? 0));
  const col = p >= 90 ? "var(--rosso)" : p >= 70 ? "var(--giallo)" : "var(--verde)";
  return nome + ' <span class="bar"><i style="width:' + p + '%;background:' + col + '"></i></span> <b>' + testo + "</b>";
}
const gb = x => Number(x ?? 0).toFixed(1);   // sempre un decimale: 11.0 / 12.0, non 11 / 12
async function aggiornaUso() {
  let u; try { u = await api("/api/uso"); } catch { return; }
  $("uCpu").innerHTML = metro("CPU", u.cpu, u.cpu == null ? "…" : u.cpu + "%");
  $("uRam").innerHTML = metro("RAM", u.ramTotGB ? 100 * u.ramUsataGB / u.ramTotGB : 0, gb(u.ramUsataGB) + " / " + gb(u.ramTotGB) + " GB");
  const g = u.gpu || [];
  document.querySelectorAll("#uso .gpu").forEach(e => e.remove());
  g.forEach((x, i) => {
    const n = g.length > 1 ? " " + i : "";
    for (const [nome, perc, testo, tit] of [["VRAM" + n, x.totGB ? 100 * x.usataGB / x.totGB : 0, gb(x.usataGB) + " / " + gb(x.totGB) + " GB", x.nome],
                                          ["GPU" + n, x.perc, Math.round(x.perc) + "%", x.nome]]) {
      const s = document.createElement("span"); s.className = "metro gpu"; s.title = tit; s.innerHTML = metro(nome, perc, testo); $("uso").appendChild(s);
    }
  });
}

async function caricaModelli() {
  const l = await api("/api/modelli");
  const s = $("lista"); s.innerHTML = '<option value="">— ' + t("modelli trovati") + ' (' + l.length + ') —</option>';
  const perCartella = {};
  for (const m of l) (perCartella[m.cartella] ??= []).push(m);
  for (const [c, ms] of Object.entries(perCartella)) {
    const g = document.createElement("optgroup"); g.label = c;
    for (const m of ms.sort((a, b) => a.nome.localeCompare(b.nome))) {
      const o = document.createElement("option"); o.value = m.file;
      o.textContent = m.nome + "  ·  " + m.gb + " GB" + (m.parti > 1 ? "  ·  " + m.parti + " " + t("parti") : "");
      g.appendChild(o);
    }
    s.appendChild(g);
  }
  s.value = $("file").value;
}
$("aggiorna").onclick = caricaModelli;
$("lista").onchange = async () => { if ($("lista").value) { $("file").value = $("lista").value; await leggiInfo(); } };
let tFile; $("file").oninput = () => { clearTimeout(tFile); tFile = setTimeout(leggiInfo, 500); };

async function leggiInfo() {
  const f = $("file").value.trim().replace(/^"|"$/g, "");
  localStorage.setItem("file", f);
  const box = $("info");
  if (!f) { info = null; box.className = "info vuota"; box.textContent = t("Scegli un modello dall'elenco o scrivi il percorso."); disegnaProgrammi(); return; }
  info = await api("/api/info?file=" + encodeURIComponent(f));
  if (info.errore) { box.className = "info vuota"; box.innerHTML = '<span class="errore">' + esc(t(info.errore)) + "</span>"; info = null; }
  else {
    box.className = "info";
    box.innerHTML =
      '<span class="k">' + t("Nome") + '</span><span>' + esc(info.nome || "—") + "</span>" +
      '<span class="k">' + t("Architettura") + '</span><span><b>' + esc(info.arch) + "</b>" + (info.strati ? " · " + info.strati + " " + t("strati") : "") + "</span>" +
      '<span class="k">' + t("Formato") + '</span><span>' + esc(info.formato.join(" + ") || "—") + (info.compresso ? ' · <span class="ok">' + t("compresso .ggufz") + '</span>' : "") + "</span>" +
      '<span class="k">' + t("Dimensione") + '</span><span>' + info.gbTotali + " GB" + (info.parti > 1 ? " " + t("in") + " " + info.parti + " " + t("parti") : "") + "</span>" +
      (info.mancanti.length ? '<span class="tutta errore">' + t("Mancano:") + " " + esc(info.mancanti.join(", ")) + "</span>" : "");
  }
  disegnaProgrammi();
}

// ---------------------------------------------------------------- programmi
function adatto(p) {
  if (!info) return { ok: null, perche: "" };
  const bf16 = info.compresso || info.formato[0] === "BF16";
  if (p.gruppo === "Strumenti") {
    if (p.id === "GgufZip") return info.compresso ? { ok: true, perche: "decomprimi o verifica" } : bf16 ? { ok: true, perche: "comprimi" } : { ok: false, perche: "serve un BF16" };
    if (p.id === "GgufCompressione") return !info.compresso && bf16 ? { ok: true } : { ok: false, perche: "serve un .gguf BF16" };
  }
  if (p.arch.length && !p.arch.includes(info.arch)) return { ok: false, perche: t("è per") + " " + p.arch.join("/") };
  if (info.compresso && !p.ggufz) return { ok: false, perche: "non legge i .ggufz" };
  if (p.soloBf16 && !bf16) return { ok: false, perche: "serve BF16 o .ggufz" };
  if (info.parti > 1 && (p.id === "GgufChat" || p.id === "GgufChatQ" || p.id === "GgufChatGPU" || p.id === "GgufChatQGPU")) return { ok: false, perche: "non legge i modelli divisi" };
  return { ok: true };
}

function disegnaProgrammi() {
  const box = $("programmi"); box.innerHTML = "";
  let gruppo = "";
  for (const p of programmi) {
    if (p.gruppo !== gruppo) { gruppo = p.gruppo; box.insertAdjacentHTML("beforeend", '<div class="gruppo">' + esc(t(gruppo)) + "</div>"); }
    const a = adatto(p);
    const badge = !p.trovato ? '<span class="badge manca">' + t("non trovato") + '</span>'
      : a.ok === true ? '<span class="badge si">' + t("adatto") + (a.perche ? " · " + esc(t(a.perche)) : "") + "</span>"
      : a.ok === false ? '<span class="badge no">' + esc(t(a.perche)) + "</span>" : "";
    const d = document.createElement("div");
    d.className = "prog" + (p.id === scelto ? " sel" : "") + (a.ok === false || !p.trovato ? " no" : "");
    d.tabIndex = 0;
    d.innerHTML = '<div class="t"><span class="n">' + esc(p.nome) + "</span>" + badge + '</div><div class="d">' + esc(t(p.descr)) + "</div>";
    d.onclick = () => { scelto = p.id; localStorage.setItem("prog", scelto); disegnaProgrammi(); disegnaOpzioni(); };
    d.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); d.onclick(); } };
    box.appendChild(d);
  }
}

function disegnaOpzioni() {
  const p = programmi.find(x => x.id === scelto), box = $("opzioni");
  $("avvia").disabled = !p;
  if (!p) { box.innerHTML = '<span class="nota">' + t("Scegli un programma.") + '</span>'; return; }
  const v = opzSalvate[p.id] || {};
  let h = "";
  for (const o of p.opzioni) {
    const id = "o_" + o.id;
    if (o.tipo === "flag") h += '<label class="flag"><input type="checkbox" id="' + id + '"' + (v[o.id] ? " checked" : "") + "> " + esc(t(o.etichetta)) + "</label>";
    else if (o.tipo === "scelta")
      h += '<label for="' + id + '">' + esc(t(o.etichetta)) + '</label><select id="' + id + '">' +
        ["comprimi", "decomprimi", "verifica"].map(x => '<option value="' + x + '"' + ((v[o.id] || o.def) === x ? " selected" : "") + ">" + t(x) + "</option>").join("") + "</select>";
    else if (o.tipo === "chiave")
      h += '<label for="' + id + '">' + esc(t(o.etichetta)) + '</label><div class="riga"><input type="text" id="' + id + '" spellcheck="false" autocomplete="off" value="' + esc(v[o.id] ?? o.def ?? "") + '">' +
        '<button type="button" class="nuovaChiave" data-per="' + id + '" style="flex:none">' + t("Crea chiave") + '</button>' +
        '<button type="button" class="copiaChiave" data-per="' + id + '" style="flex:none">' + t("Copia") + '</button></div>' +
        '<div class="nota">' + t("La stessa chiave va messa nel programma che usa il server (per esempio pi, come apiKey).") + '</div>';
    else h += '<label for="' + id + '">' + esc(t(o.etichetta)) + '</label><input type="text" id="' + id + '" spellcheck="false" value="' + esc(v[o.id] ?? o.def ?? "") + '">';
  }
  if (!p.trovato) h += '<div class="nota errore">' + t("Programma non trovato: copia la sua cartella") + " " + esc(p.id) + (sistema.so === "Windows" ? "_exe" : "_linux") + " " + t("dentro") + " " + esc(sistema.radice) + ".</div>";
  if (p.gruppo === "Chat su GPU" && !sistema.gpu) h += '<div class="nota avviso">' + t("Su questo PC non c'è una GPU NVIDIA: il programma andrà solo sulla CPU.") + '</div>';
  box.innerHTML = h || '<span class="nota">' + t("Nessuna opzione.") + '</span>';
  for (const b of box.querySelectorAll(".nuovaChiave")) b.onclick = () => { $(b.dataset.per).value = creaChiave(); leggiOpzioni(p); };
  for (const b of box.querySelectorAll(".copiaChiave")) b.onclick = () => copiaChiave($(b.dataset.per), b);
}

// chiave API casuale (24 byte dal generatore crittografico del browser), stile "sk-..."
function creaChiave() {
  const b = crypto.getRandomValues(new Uint8Array(24));
  return "sk-" + Array.from(b, x => x.toString(16).padStart(2, "0")).join("");
}

async function copiaChiave(e, b) {
  if (!e.value) return;
  try { await navigator.clipboard.writeText(e.value); }
  catch { e.select(); document.execCommand("copy"); }
  const prima = b.textContent; b.textContent = t("Copiata"); setTimeout(() => b.textContent = prima, 1500);
}

function leggiOpzioni(p) {
  const v = {};
  for (const o of p.opzioni) {
    const e = $("o_" + o.id); if (!e) continue;
    v[o.id] = o.tipo === "flag" ? e.checked : e.value;
  }
  opzSalvate[p.id] = v; localStorage.setItem("opz", JSON.stringify(opzSalvate));
  return v;
}

$("avvia").onclick = async () => {
  const p = programmi.find(x => x.id === scelto); if (!p) return;
  $("msg").textContent = "";
  const r = await api("/api/avvia", { prog: p.id, file: $("file").value.trim(), opzioni: leggiOpzioni(p) });
  if (r.errore) { $("msg").innerHTML = '<span class="errore">' + esc(t(r.errore)) + "</span>"; return; }
  attivo = r.id; await aggiornaLavori(); mostra(r.id);
};

// ---------------------------------------------------------------- lavori e terminale
const stati = {};    // id → { da, righe, cur, cr, finito, chat }
let attivo = null, lista = [], tPoll = null;

async function aggiornaLavori() {
  lista = await api("/api/lavori");
  const box = $("schede"); box.innerHTML = "";
  for (const l of lista) {
    const s = document.createElement("div");
    s.className = "scheda" + (l.id === attivo ? " att" : "");
    s.tabIndex = 0;
    s.innerHTML = '<span class="punto' + (l.finito ? (l.codice ? " err" : " fine") : "") + '"></span>' + esc(tTitolo(l.titolo)) + '<span class="x" title="' + t("chiudi") + '">✕</span>';
    s.onclick = e => { if (e.target.classList.contains("x")) chiudi(l.id); else mostra(l.id); };
    box.appendChild(s);
  }
  if (attivo !== null && !lista.some(l => l.id === attivo)) attivo = null;
  if (attivo === null && lista.length) mostra(lista[lista.length - 1].id);
  if (!lista.length) { $("terminale").hidden = true; $("barra").hidden = true; $("vuoto").hidden = false; }
  aggiornaBarra();
}

function aggiornaBarra() {
  const l = lista.find(x => x.id === attivo);
  $("barra").hidden = !l;
  if (!l) return;
  const vivo = !l.finito;
  $("domanda").disabled = !(l.chat && vivo); $("invia").disabled = !(l.chat && vivo); $("ferma").disabled = !vivo;
  $("domanda").placeholder = t(l.chat ? (vivo ? "Scrivi la domanda e premi Invio (Maiusc+Invio per andare a capo)" : "Programma terminato") : "Questo programma non fa domande");
}

function mostra(id) {
  attivo = id;
  stati[id] ??= { da: 0, righe: [], cur: "", cr: false };
  for (const s of document.querySelectorAll(".scheda")) s.classList.remove("att");
  const i = lista.findIndex(l => l.id === id); if (i >= 0) $("schede").children[i].classList.add("att");
  $("vuoto").hidden = true; $("terminale").hidden = false;
  disegnaTerminale(true); aggiornaBarra();
  clearTimeout(tPoll); poll();
}

async function poll() {
  const id = attivo; if (id === null) return;
  const s = stati[id];
  let r;
  try { r = await api("/api/uscita?id=" + id + "&da=" + s.da); } catch { tPoll = setTimeout(poll, 1000); return; }
  if (id !== attivo) return;
  if (r.errore) return;
  if (r.testo) { aggiungi(s, LINGUA === "en" ? r.testo.replace(/\[programma terminato, codice (-?\d+)\]/g, "[program ended, code $1]") : r.testo); disegnaTerminale(false); }
  s.da = r.lung;
  const l = lista.find(x => x.id === id);
  if (l && r.finito && !l.finito) { l.finito = true; l.codice = r.codice; aggiornaLavori(); }
  tPoll = setTimeout(poll, r.finito ? 1500 : 200);
}

function aggiungi(s, t) {
  for (const ch of t) {
    if (s.cr) { s.cr = false; if (ch !== "\n") s.cur = ""; }
    if (ch === "\n") { s.righe.push(s.cur); s.cur = ""; }
    else if (ch === "\r") s.cr = true;
    else s.cur += ch;
  }
  if (s.righe.length > 6000) s.righe.splice(0, s.righe.length - 5000);
}

function disegnaTerminale(forza) {
  const s = stati[attivo]; if (!s) return;
  const t = $("terminale");
  const giu = forza || t.scrollHeight - t.scrollTop - t.clientHeight < 60;
  t.textContent = s.righe.join("\n") + "\n" + s.cur;
  if (giu) t.scrollTop = t.scrollHeight;
}

async function invia() {
  const testo = $("domanda").value.trim();
  if (!testo || attivo === null) return;
  $("domanda").value = "";
  await api("/api/scrivi", { id: attivo, testo: testo.replace(/\n/g, " ") });
}
$("invia").onclick = invia;
$("domanda").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); invia(); } };
$("ferma").onclick = async () => { if (attivo !== null) await api("/api/ferma", { id: attivo }); };
async function chiudi(id) {
  const l = lista.find(x => x.id === id);
  if (l && !l.finito && !confirm(t("Il programma è ancora in funzione: fermarlo e chiudere la scheda?"))) return;
  await api("/api/chiudi", { id }); delete stati[id]; if (attivo === id) attivo = null; await aggiornaLavori();
}
</script>
</body>
</html>
"""";
}
