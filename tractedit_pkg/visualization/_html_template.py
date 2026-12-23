"""Offline single-file HTML/CSS/WebGL viewer template for TractEdit."""

from __future__ import annotations

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="__THEME__">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TractEdit — Offline Viewer</title>
<style>
:root{
  --bg-window:#2d2d2d;
  --bg-panel:#232323;
  --bg-header:#333538;
  --bg-raised:#3d3d3d;
  --bg-hover:#4d4d4d;
  --border:#42454a;
  --border-strong:#6e737b;
  --border-ctrl:#787e87;
  --tree-hover:rgba(255,255,255,0.06);
  --viewport-gap:#2b2d30;
  --text:#dcdcdc;
  --text-muted:#aaaaaa;
  --accent:#44cbd7;
  --highlight:#267bb9;
  --focus:#b0dcff;
  --canvas-3d:#1a1a1a;
  --canvas-2d:#000000;
  --hud-bg:rgba(26,26,26,0.86);
  --hud-text:#e6e6e6;
  --error-bg:rgba(44,18,18,0.94);
  --error-border:#e06c6c;
  --error-text:#ffd6d6;
}
html[data-theme="light"]{
  --bg-window:#f0f0f0;
  --bg-panel:#ffffff;
  --bg-header:#e8eaed;
  --bg-raised:#e0e0e0;
  --bg-hover:#d4d6da;
  --border:#d0d4da;
  --border-strong:#8e959f;
  --border-ctrl:#7c838e;
  --tree-hover:rgba(0,0,0,0.04);
  --text:#1e1e1e;
  --text-muted:#525252;
  --accent:#006673;
  --highlight:#006ab8;
  --focus:#0c2d57;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{
  height:100%;
  margin:0;
  overflow:hidden;
  background:var(--bg-window);
  color:var(--text);
  font:12px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;
}
button,input,select{font:inherit;color:inherit}
button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{
  outline:2px solid var(--focus);
  outline-offset:2px;
}
button:disabled,input:disabled,select:disabled{
  cursor:not-allowed;
}
#app{
  display:flex;
  flex-direction:column;
  height:100%;
  width:100%;
}
#topbar{
  height:38px;
  flex:0 0 38px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:10px;
  padding:0 10px;
  background:var(--bg-header);
  border-bottom:1px solid var(--border);
  user-select:none;
}
.brand-group{
  display:flex;
  align-items:center;
  gap:8px;
  min-width:0;
  overflow:hidden;
}
.brand-title{
  margin:0;
  font-size:13px;
  font-weight:600;
  letter-spacing:-0.01em;
  white-space:nowrap;
  flex-shrink:0;
}
.toolbar-right{
  display:flex;
  align-items:center;
  gap:7px;
  flex-shrink:0;
}
.tb-sep{
  width:1px;
  height:18px;
  background:var(--border-strong);
  flex-shrink:0;
}
.seg-group{
  display:inline-flex;
  align-items:center;
  background:var(--bg-panel);
  border:1px solid var(--border-ctrl);
  border-radius:4px;
  padding:1px;
  gap:1px;
}
.seg-btn,.tb-btn{
  min-height:24px;
  background:transparent;
  border:1px solid transparent;
  border-radius:3px;
  padding:2px 8px;
  line-height:1.25;
  cursor:pointer;
  color:var(--text);
  white-space:nowrap;
}
.seg-btn:hover:not(:disabled):not(.active),.tb-btn:hover:not(:disabled):not(.active){
  background:var(--bg-hover);
}
.seg-btn.active,.tb-btn.active{
  background:var(--highlight);
  color:#ffffff;
}
.tb-btn{
  background:var(--bg-raised);
  border-color:var(--border-ctrl);
}
.tb-btn.active{
  border-color:var(--highlight);
}
.cam-btn{
  min-width:24px;
  padding:2px 5px;
  text-align:center;
  font-weight:600;
}
.seg-btn:disabled,.tb-btn:disabled,.mini-btn:disabled{
  opacity:0.42;
}
#main-body{
  position:relative;
  display:flex;
  flex:1;
  min-height:0;
  min-width:0;
}
#side-backdrop{
  display:none;
}
#side{
  width:268px;
  flex:0 0 268px;
  min-width:200px;
  max-width:min(520px,85vw);
  display:flex;
  flex-direction:column;
  background:var(--bg-panel);
  border-right:1px solid var(--border);
  overflow:hidden;
}
#side.collapsed{
  display:none;
}
#side-resizer{
  width:5px;
  flex:0 0 5px;
  cursor:ew-resize;
  background:var(--bg-window);
  border-right:1px solid var(--border);
  touch-action:none;
  position:relative;
  z-index:5;
}
#side-resizer:hover,#side-resizer.dragging,#side-resizer:focus-visible{
  background:var(--highlight);
  outline:none;
}
#restore-side{
  position:absolute;
  top:50%;
  left:0;
  transform:translateY(-50%);
  z-index:18;
  min-width:24px;
  min-height:44px;
  padding:4px 5px;
  background:var(--bg-header);
  color:var(--text);
  border:1px solid var(--border-ctrl);
  border-left:none;
  border-radius:0 4px 4px 0;
  cursor:pointer;
  display:flex;
  align-items:center;
  justify-content:center;
  font-size:13px;
  box-shadow:2px 0 8px rgba(0,0,0,0.28);
}
#restore-side:hover{
  background:var(--bg-hover);
}
.tree-header{
  flex:0 0 auto;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:6px;
  padding:4px 6px 4px 10px;
  background:var(--bg-header);
  border-bottom:1px solid var(--border);
  font-size:11px;
  font-weight:600;
  color:var(--text-muted);
  user-select:none;
}
.panel-hide-btn{
  min-width:24px;
  min-height:24px;
  padding:0 5px;
  background:transparent;
  border:1px solid transparent;
  border-radius:3px;
  color:var(--text-muted);
  cursor:pointer;
  font-size:13px;
  line-height:1;
}
.panel-hide-btn:hover{
  background:var(--bg-hover);
  border-color:var(--border-ctrl);
  color:var(--text);
}
#side-top{
  flex:0 0 auto;
  min-height:76px;
  max-height:62%;
  overflow-y:auto;
  overflow-x:hidden;
}
#side-bottom{
  flex:1 1 0;
  min-height:0;
  display:flex;
  flex-direction:column;
  overflow-y:auto;
  overflow-x:hidden;
}
.tree-wrap{
  padding:4px 6px 6px;
}
.tree-sec{
  margin:0 0 2px;
}
.tree-branch>summary,.tree-sub>summary{
  list-style:none;
}
.tree-branch>summary::-webkit-details-marker,.tree-sub>summary::-webkit-details-marker{
  display:none;
}
.tree-row{
  display:flex;
  align-items:center;
  gap:6px;
  min-height:24px;
  padding:1px 6px;
  border-radius:3px;
  cursor:pointer;
  user-select:none;
}
.tree-row:hover{
  background:var(--tree-hover);
}
.tree-branch>summary::before,.tree-sub>summary::before{
  content:"\25B8";
  width:10px;
  text-align:center;
  font-size:11px;
  color:var(--text-muted);
  flex-shrink:0;
}
.tree-branch[open]>summary::before,.tree-sub[open]>summary::before{
  content:"\25BE";
}
.tree-folder{
  width:13px;
  height:13px;
  color:var(--text-muted);
  flex-shrink:0;
}
.tree-heading{
  margin:0;
  font-size:13px;
  font-weight:600;
  color:var(--text);
}
.tree-item{
  padding-left:18px;
}
.tree-item input[type="checkbox"]{
  margin:0;
  accent-color:var(--accent);
  width:14px;
  height:14px;
  flex-shrink:0;
}
.tree-children{
  padding-left:20px;
}
.tree-info-toggle{
  font-size:11px;
  color:var(--text-muted);
}
.tree-info-list{
  margin:2px 0 4px 10px;
  padding-left:8px;
  border-left:1px solid var(--border);
  font-size:11px;
  color:var(--text-muted);
  font-variant-numeric:tabular-nums;
}
.tree-info-row{
  padding:1px 0;
  line-height:1.35;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}
.tree-info-row strong{
  color:var(--text);
  font-weight:500;
}
.align-radios{
  display:flex;
  flex-direction:column;
  padding-left:16px;
  margin:1px 0 3px;
}
.tree-radio{
  min-height:24px;
  width:100%;
  text-align:left;
  background:transparent;
  border:1px solid transparent;
  border-radius:3px;
  padding:1px 6px;
  font-size:11px;
  color:var(--text-muted);
  cursor:pointer;
}
.tree-radio:hover:not(:disabled){
  background:var(--tree-hover);
  color:var(--text);
}
.tree-radio.active{
  color:var(--text);
  font-weight:600;
}
.tree-radio:disabled{
  opacity:0.45;
}
.prop-row{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:6px;
  margin:4px 4px 3px 6px;
  font-size:11px;
  color:var(--text-muted);
}
.te-select{
  flex:1;
  min-width:0;
  min-height:24px;
  background:var(--bg-raised);
  color:var(--text);
  border:1px solid var(--border-ctrl);
  border-radius:3px;
  padding:1px 5px;
  font-size:11px;
  cursor:pointer;
}
.te-select:disabled{
  opacity:0.45;
}
.tree-slider{
  margin:3px 4px 4px 6px;
}
.pill-sep{
  height:10px;
  flex:0 0 10px;
  background:var(--bg-window);
  border-top:1px solid var(--border);
  border-bottom:1px solid var(--border);
  display:flex;
  align-items:center;
  justify-content:center;
  cursor:ns-resize;
  touch-action:none;
  user-select:none;
}
.pill-sep span{
  width:34px;
  height:3px;
  border-radius:99px;
  background:var(--border-strong);
}
.pill-sep:hover span,.pill-sep.dragging span,.pill-sep:focus-visible span{
  background:var(--focus);
}
.pill-sep:focus-visible{
  outline:2px solid var(--focus);
  outline-offset:-2px;
}
.ctrl-sec{
  padding:6px 12px;
  border-bottom:1px solid var(--border);
}
.sub-title{
  font-size:11px;
  font-weight:600;
  color:var(--text-muted);
  margin:0 0 4px;
}
.dep-disabled{
  opacity:0.45;
}
.dep-disabled label,.dep-disabled input,.dep-disabled select{
  cursor:not-allowed;
}
.check-row{
  display:flex;
  align-items:center;
  gap:7px;
  min-height:24px;
  margin:1px 0;
  cursor:pointer;
  user-select:none;
}
.check-row input[type="checkbox"]{
  margin:0;
  accent-color:var(--accent);
  width:14px;
  height:14px;
  flex-shrink:0;
}
.row-name{
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
  min-width:0;
  flex:1;
}
.plane-row{
  display:grid;
  grid-template-columns:repeat(3,minmax(0,1fr));
  gap:4px;
  margin:2px 0;
}
.plane-row .check-row{
  gap:5px;
}
.slider-row{
  display:flex;
  flex-direction:column;
  gap:2px;
  margin:4px 0;
}
.slider-head{
  display:flex;
  align-items:center;
  justify-content:space-between;
  font-size:11px;
  color:var(--text-muted);
}
.slider-val{
  color:var(--text);
  font-variant-numeric:tabular-nums;
}
input[type="range"]{
  width:100%;
  margin:0;
  height:18px;
  accent-color:var(--accent);
  cursor:pointer;
}
.info-line{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  font-size:11px;
  color:var(--text-muted);
  margin:4px 0 0;
}
.info-line strong{
  color:var(--text);
  font-weight:500;
  font-variant-numeric:tabular-nums;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}
.ras-grid{
  display:grid;
  grid-template-columns:auto repeat(3,minmax(0,1fr));
  align-items:center;
  gap:4px;
  margin:5px 0 2px;
  padding:4px 6px;
  background:var(--bg-window);
  border:1px solid var(--border);
  border-radius:3px;
  font-size:11px;
  font-variant-numeric:tabular-nums;
  text-align:center;
}
.ras-grid .ras-unit{
  color:var(--text-muted);
  text-align:left;
  padding-right:4px;
  border-right:1px solid var(--border);
  white-space:nowrap;
}
.ras-grid span{
  color:var(--text-muted);
  margin-right:2px;
}
.control-row{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:6px;
  margin:6px 0;
  font-size:11px;
  color:var(--text-muted);
}
.wl-block{
  margin-top:6px;
}
.wl-head{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:6px;
  margin:0 0 3px;
  font-size:11px;
  color:var(--text-muted);
  font-variant-numeric:tabular-nums;
}
.mini-btn{
  min-height:24px;
  background:var(--bg-raised);
  border:1px solid var(--border-ctrl);
  border-radius:3px;
  padding:2px 8px;
  font-size:11px;
  cursor:pointer;
  color:var(--text);
}
.mini-btn:hover:not(:disabled){
  background:var(--bg-hover);
}
#side-footer{
  margin-top:auto;
  padding:5px 12px 6px;
  font-size:11px;
  line-height:1.45;
  color:var(--text-muted);
}
.exclusion-notes:empty{
  display:none;
}
.exclusion-notes{
  margin:0 0 8px;
}
.exclusion-notes .note{
  margin:0 0 4px;
  padding:5px 7px;
  background:var(--bg-window);
  border:1px solid var(--border-ctrl);
  border-radius:3px;
  color:var(--text);
}
.footer-details summary{
  display:flex;
  align-items:center;
  gap:6px;
  min-height:24px;
  cursor:pointer;
  font-size:11px;
  font-weight:600;
  color:var(--text-muted);
  list-style:none;
  user-select:none;
}
.footer-details summary::-webkit-details-marker{
  display:none;
}
.footer-details summary::before{
  content:"\25B8";
  font-size:11px;
}
.footer-details[open] summary::before{
  content:"\25BE";
}
.footer-details[open] summary{
  color:var(--text);
  margin-bottom:5px;
}
.hint-list{
  margin:0 0 7px;
  padding:0;
  list-style:none;
}
.hint-list li{
  margin:2px 0;
}
.note{
  margin:6px 0 0;
  color:var(--text-muted);
  font-size:11px;
  line-height:1.45;
}
#workspace{
  flex:1;
  min-width:0;
  min-height:0;
  display:grid;
  gap:1px;
  background:var(--viewport-gap);
}
#workspace[data-layout="standard"]{
  grid-template-columns:repeat(3,minmax(0,1fr));
  grid-template-rows:minmax(0,68fr) minmax(0,32fr);
}
#workspace[data-layout="standard"] #pane-3d{
  grid-column:1 / span 3;
  grid-row:1;
}
#workspace[data-layout="grid"]{
  grid-template-columns:repeat(2,minmax(0,1fr));
  grid-template-rows:repeat(2,minmax(0,1fr));
}
#workspace[data-layout="3d"]{
  grid-template-columns:1fr;
  grid-template-rows:1fr;
}
#workspace[data-layout="3d"] .pane-2d{
  display:none;
}
.pane{
  position:relative;
  min-width:0;
  min-height:0;
  overflow:hidden;
}
#pane-3d{
  background:var(--canvas-3d);
}
.pane-2d{
  background:var(--canvas-2d);
}
.pane canvas{
  display:block;
  width:100%;
  height:100%;
  touch-action:none;
}
#canvas{
  cursor:grab;
}
#canvas:active{
  cursor:grabbing;
}
#canvas:focus-visible{
  outline:2px solid var(--focus);
  outline-offset:-2px;
}
.pane-2d canvas{
  cursor:crosshair;
}
.pane-2d.slices-hidden canvas{
  cursor:default;
}
.pane-2d.slices-hidden .orient-lbl{
  display:none;
}
#orient-cube{
  position:absolute;
  right:8px;
  bottom:8px;
  width:72px;
  height:72px;
  cursor:default;
  touch-action:none;
}
#hud-status{
  position:absolute;
  left:10px;
  bottom:8px;
  padding:3px 7px;
  background:var(--hud-bg);
  color:var(--hud-text);
  font-size:11px;
  font-variant-numeric:tabular-nums;
  border-radius:3px;
  pointer-events:none;
  max-width:calc(100% - 104px);
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
#hud-status:empty{
  display:none;
}
#loading-status{
  position:absolute;
  top:50%;
  left:50%;
  transform:translate(-50%,-50%);
  padding:6px 12px;
  background:var(--hud-bg);
  border:1px solid var(--border-strong);
  border-radius:4px;
  color:var(--hud-text);
  font-size:11px;
  pointer-events:none;
  z-index:5;
}
#scalar-legend{
  position:absolute;
  right:10px;
  top:10px;
  display:flex;
  flex-direction:column;
  align-items:flex-end;
  gap:4px;
  padding:6px;
  background:var(--hud-bg);
  color:var(--hud-text);
  border-radius:3px;
  pointer-events:none;
  font-size:11px;
  font-variant-numeric:tabular-nums;
}
#scalar-legend[hidden]{display:none}
.legend-body{
  display:flex;
  align-items:stretch;
  gap:5px;
}
#scalar-bar{
  width:12px;
  height:112px;
  border:1px solid rgba(255,255,255,0.22);
}
.legend-ticks{
  display:flex;
  flex-direction:column;
  justify-content:space-between;
  text-align:right;
}
#error{
  position:absolute;
  top:12px;
  left:12px;
  max-width:min(440px,calc(100% - 24px));
  padding:8px 12px;
  background:var(--error-bg);
  border:1px solid var(--error-border);
  border-radius:4px;
  color:var(--error-text);
  line-height:1.45;
  z-index:10;
}
#error:empty{
  display:none;
}
.view-tag{
  position:absolute;
  top:5px;
  left:6px;
  padding:1px 6px;
  background:rgba(0,0,0,0.62);
  border-radius:3px;
  font-size:11px;
  color:#eaeaea;
  font-variant-numeric:tabular-nums;
  pointer-events:none;
  user-select:none;
}
.orient-lbl{
  position:absolute;
  font-size:11px;
  font-weight:600;
  color:#e4e4e4;
  text-shadow:0 1px 2px #000,0 0 4px #000,0 0 8px rgba(0,0,0,0.9);
  pointer-events:none;
  user-select:none;
  line-height:1;
}
.orient-top{top:4px;left:50%;transform:translateX(-50%)}
.orient-bottom{bottom:4px;left:50%;transform:translateX(-50%)}
.orient-left{left:5px;top:50%;transform:translateY(-50%)}
.orient-right{right:5px;top:50%;transform:translateY(-50%)}
@media (max-width:860px){
  #side-backdrop{
    display:block;
    position:absolute;
    inset:0;
    z-index:19;
    background:rgba(0,0,0,0.45);
  }
  #side{
    position:absolute;
    top:0;
    bottom:0;
    left:0;
    z-index:20;
    border-right:1px solid var(--border-strong);
    box-shadow:4px 0 18px rgba(0,0,0,0.38);
  }
  #side-resizer{
    display:none!important;
  }
}
@media (max-width:700px){
  .cam-presets,.tb-sep{display:none}
}
@media (prefers-reduced-motion:reduce){
  *{transition:none!important;animation:none!important}
}
</style>
</head>
<body>
<div id="app">
  <header id="topbar">
    <div class="brand-group">
      <button id="toggle-side" class="tb-btn active" type="button" title="Toggle Data Panel ([)" aria-controls="side" aria-expanded="true" aria-pressed="true">Panel</button>
      <h1 class="brand-title">TractEdit</h1>
    </div>
    <div class="toolbar-right">
      <div id="layout-group" class="seg-group" role="group" aria-label="Viewport layout" hidden>
        <button class="seg-btn active" type="button" data-layout="standard" aria-pressed="true" title="Standard layout (1)">Standard</button>
        <button class="seg-btn" type="button" data-layout="grid" aria-pressed="false" title="2 by 2 grid layout (2)">2 &times; 2</button>
        <button class="seg-btn" type="button" data-layout="3d" aria-pressed="false" title="3D-only layout (3)">3D</button>
      </div>
      <span id="tb-layout-sep" class="tb-sep" aria-hidden="true" hidden></span>
      <div class="seg-group cam-presets" role="group" aria-label="3D camera presets">
        <button class="seg-btn cam-btn" type="button" data-cam="A" title="Anterior view" aria-label="Anterior view" aria-pressed="false">A</button>
        <button class="seg-btn cam-btn" type="button" data-cam="P" title="Posterior view" aria-label="Posterior view" aria-pressed="false">P</button>
        <button class="seg-btn cam-btn" type="button" data-cam="L" title="Left view" aria-label="Left view" aria-pressed="false">L</button>
        <button class="seg-btn cam-btn" type="button" data-cam="R" title="Right view" aria-label="Right view" aria-pressed="false">R</button>
        <button class="seg-btn cam-btn" type="button" data-cam="S" title="Superior view" aria-label="Superior view" aria-pressed="false">S</button>
        <button class="seg-btn cam-btn" type="button" data-cam="I" title="Inferior view" aria-label="Inferior view" aria-pressed="false">I</button>
      </div>
      <button id="btn-ortho" class="tb-btn" type="button" aria-pressed="false" title="Toggle orthographic projection (O)">Ortho</button>
      <button id="btn-reset-cam" class="tb-btn" type="button" title="Reset 3D camera (R)">Reset</button>
    </div>
  </header>

  <div id="main-body">
    <div id="side-backdrop" hidden></div>
    <button id="restore-side" type="button" title="Show Data Panel ([)" aria-label="Show Data Panel" aria-controls="side" hidden>&#x25B8;</button>
    <aside id="side" aria-label="Data Panel">
      <div class="tree-header">
        <span>Loaded Data</span>
        <button id="close-side" class="panel-hide-btn" type="button" aria-label="Hide Data Panel" title="Hide Data Panel ([)">&#x25C2;</button>
      </div>
      <div id="side-top">
        <div class="tree-wrap">
          <section id="section-bundle" class="tree-sec" aria-labelledby="title-bundle" hidden>
            <details class="tree-branch" open>
              <summary class="tree-row">
                <svg class="tree-folder" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M1.5 3A1.5 1.5 0 0 1 3 1.5h3.17a1.5 1.5 0 0 1 1.06.44l.83.83c.14.14.33.23.53.23H13A1.5 1.5 0 0 1 14.5 4.5v8A1.5 1.5 0 0 1 13 14H3a1.5 1.5 0 0 1-1.5-1.5V3z"/></svg>
                <h2 id="title-bundle" class="tree-heading">Tractogram</h2>
              </summary>
              <label class="tree-row tree-item">
                <input id="streamlines" type="checkbox" checked>
                <span id="bundle-name" class="row-name">Streamlines</span>
              </label>
              <div id="bundle-dep" class="tree-children">
                <details id="bundle-info-node" class="tree-sub">
                  <summary class="tree-row tree-info-toggle">Information</summary>
                  <div id="bundle-info-list" class="tree-info-list"></div>
                </details>
                <div class="prop-row">
                  <label for="bundle-color">Color</label>
                  <select id="bundle-color" class="te-select" aria-label="Streamline color mode"></select>
                </div>
                <div class="slider-row tree-slider">
                  <div class="slider-head">
                    <label for="opacity">Opacity</label>
                    <span id="opacity-val" class="slider-val">100%</span>
                  </div>
                  <input id="opacity" type="range" min="0" max="100" value="100" aria-valuetext="100%">
                </div>
              </div>
            </details>
          </section>

          <section id="section-anatomy" class="tree-sec" aria-labelledby="title-anatomy" hidden>
            <details class="tree-branch" open>
              <summary class="tree-row">
                <svg class="tree-folder" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M1.5 3A1.5 1.5 0 0 1 3 1.5h3.17a1.5 1.5 0 0 1 1.06.44l.83.83c.14.14.33.23.53.23H13A1.5 1.5 0 0 1 14.5 4.5v8A1.5 1.5 0 0 1 13 14H3a1.5 1.5 0 0 1-1.5-1.5V3z"/></svg>
                <h2 id="title-anatomy" class="tree-heading">Anatomical Image</h2>
              </summary>
              <label class="tree-row tree-item">
                <input id="slices" type="checkbox" checked>
                <span id="anat-name" class="row-name">Slices</span>
              </label>
              <div id="anat-tree-dep" class="tree-children">
                <details id="anat-info-node" class="tree-sub">
                  <summary class="tree-row tree-info-toggle">Information</summary>
                  <div id="anat-info-list" class="tree-info-list"></div>
                </details>
                <details id="oblique-controls" class="tree-sub" open hidden>
                  <summary id="align-summary" class="tree-row tree-info-toggle">Slice alignment &middot; World RAS</summary>
                  <div class="align-radios" role="group" aria-label="Slice alignment">
                    <button id="mode-world-ras" class="tree-radio" type="button" aria-pressed="false">World RAS</button>
                    <button id="mode-native" class="tree-radio" type="button" aria-pressed="false">Native Voxel Grid</button>
                  </div>
                </details>
              </div>
            </details>
          </section>
        </div>
      </div>

      <div id="anat-pill-sep" class="pill-sep" role="separator" aria-orientation="horizontal" aria-label="Resize Loaded Data and Slice controls" tabindex="0" title="Drag to resize Loaded Data and slice controls (double-click to reset)" hidden><span></span></div>

      <div id="side-bottom">
        <div id="anat-dep" hidden>
          <div class="ctrl-sec">
            <div class="sub-title">3D Planes &amp; Slices</div>
            <div class="slider-row">
              <div class="slider-head">
                <label for="slice-opacity">3D Opacity</label>
                <span id="slice-opacity-val" class="slider-val">100%</span>
              </div>
              <input id="slice-opacity" type="range" min="0" max="100" value="100" aria-valuetext="100%">
            </div>
            <div class="plane-row">
              <label class="check-row"><input id="plane-axial" type="checkbox" checked><span>Axial</span></label>
              <label class="check-row"><input id="plane-coronal" type="checkbox" checked><span>Coronal</span></label>
              <label class="check-row"><input id="plane-sagittal" type="checkbox" checked><span>Sagittal</span></label>
            </div>

            <div id="slice-sliders">
              <div class="slider-row">
                <div class="slider-head">
                  <label id="lbl-z" for="slider-z">Axial (Z)</label>
                  <span id="val-z" class="slider-val">0</span>
                </div>
                <input id="slider-z" type="range" min="0" max="0" value="0">
              </div>
              <div class="slider-row">
                <div class="slider-head">
                  <label id="lbl-y" for="slider-y">Coronal (Y)</label>
                  <span id="val-y" class="slider-val">0</span>
                </div>
                <input id="slider-y" type="range" min="0" max="0" value="0">
              </div>
              <div class="slider-row">
                <div class="slider-head">
                  <label id="lbl-x" for="slider-x">Sagittal (X)</label>
                  <span id="val-x" class="slider-val">0</span>
                </div>
                <input id="slider-x" type="range" min="0" max="0" value="0">
              </div>
              <div id="ras-readout" class="ras-grid" role="group" aria-label="RAS coordinates in millimetres">
                <span class="ras-unit">RAS (mm)</span>
                <div><span>R</span><b id="ras-r">0.0</b></div>
                <div><span>A</span><b id="ras-a">0.0</b></div>
                <div><span>S</span><b id="ras-s">0.0</b></div>
              </div>
              <label id="crosshairs-row" class="check-row"><input id="show-crosshairs" type="checkbox" checked><span>2D Crosshairs</span></label>
            </div>
          </div>

          <div id="anat-display-group" class="ctrl-sec" hidden>
            <div class="sub-title">Display</div>
            <div id="interp-controls" class="control-row" hidden>
              <span>Interpolation</span>
              <div class="seg-group" role="group" aria-label="Slice interpolation">
                <button id="interp-linear" class="seg-btn" type="button" aria-pressed="false">Linear</button>
                <button id="interp-nearest" class="seg-btn" type="button" aria-pressed="false">Nearest</button>
              </div>
            </div>

            <div id="wl-controls" class="wl-block" hidden>
              <div class="wl-head">
                <span id="wl-readout">W/L Auto</span>
                <button id="btn-reset-wl" class="mini-btn" type="button">Reset W/L</button>
              </div>
              <div class="slider-row">
                <div class="slider-head">
                  <label for="wl-window">Window</label>
                  <span id="wl-window-val" class="slider-val">Auto</span>
                </div>
                <input id="wl-window" type="range" min="1" max="510" step="1" value="255">
              </div>
              <div class="slider-row">
                <div class="slider-head">
                  <label for="wl-level">Level</label>
                  <span id="wl-level-val" class="slider-val">Auto</span>
                </div>
                <input id="wl-level" type="range" min="0" max="255" step="1" value="128">
              </div>
            </div>
          </div>
        </div>

        <div id="side-footer">
          <div class="exclusion-notes"><!--EXCLUSION_NOTES--></div>
          <details class="footer-details">
            <summary>Controls &amp; export info</summary>
            <ul class="hint-list">
              <li><strong>3D:</strong> Left drag rotate &middot; Shift+Left / Mid pan</li>
              <li><strong>3D:</strong> Right drag / Wheel zoom &middot; Ctrl+Left roll</li>
              <li id="hint-2d" hidden><strong>2D:</strong> Click/drag navigate &middot; Wheel slice &middot; Shift+Drag W/L</li>
              <li><strong>Keys:</strong> Arrows slice &middot; Shift+Arrows orbit &middot; +/- zoom &middot; R reset &middot; O ortho &middot; 1-3 layout</li>
            </ul>
            <p class="note"><strong>Offline visual export.</strong> No external JavaScript libraries or network access are required. This is not a quantitative scientific export: streamlines and anatomical volumes may be bounded for browser display. Scanner-RAS geometry and affine transforms are preserved.</p>
          </details>
        </div>
      </div>
    </aside>
    <div id="side-resizer" role="separator" aria-orientation="vertical" aria-label="Resize Data Panel width" tabindex="0" title="Drag to resize Data Panel width (double-click to reset)"></div>

    <main id="workspace" data-layout="3d">
      <div id="pane-3d" class="pane">
        <canvas id="canvas" tabindex="0" role="img" aria-label="3D tractography and anatomical slice viewport"></canvas>
        <canvas id="orient-cube" width="144" height="144" role="img" aria-label="3D orientation cube — click a face to align camera" title="Click a face to align 3D camera"></canvas>
        <div id="scalar-legend" hidden>
          <div id="scalar-title"></div>
          <div class="legend-body">
            <div id="scalar-ticks" class="legend-ticks"></div>
            <div id="scalar-bar"></div>
          </div>
        </div>
        <div id="loading-status" role="status" aria-live="polite" hidden>Loading volume&hellip;</div>
        <div id="hud-status" role="status" aria-live="polite"></div>
        <div id="error" role="alert"></div>
      </div>

      <div id="pane-axial" class="pane pane-2d" data-view="axial">
        <canvas id="slice-axial" role="img" aria-label="Axial 2D anatomical slice"></canvas>
        <div id="tag-axial" class="view-tag">Axial</div>
        <span class="orient-lbl orient-top" aria-hidden="true">A</span>
        <span class="orient-lbl orient-bottom" aria-hidden="true">P</span>
        <span class="orient-lbl orient-left" aria-hidden="true">R</span>
        <span class="orient-lbl orient-right" aria-hidden="true">L</span>
      </div>

      <div id="pane-coronal" class="pane pane-2d" data-view="coronal">
        <canvas id="slice-coronal" role="img" aria-label="Coronal 2D anatomical slice"></canvas>
        <div id="tag-coronal" class="view-tag">Coronal</div>
        <span class="orient-lbl orient-top" aria-hidden="true">S</span>
        <span class="orient-lbl orient-bottom" aria-hidden="true">I</span>
        <span class="orient-lbl orient-left" aria-hidden="true">R</span>
        <span class="orient-lbl orient-right" aria-hidden="true">L</span>
      </div>

      <div id="pane-sagittal" class="pane pane-2d" data-view="sagittal">
        <canvas id="slice-sagittal" role="img" aria-label="Sagittal 2D anatomical slice"></canvas>
        <div id="tag-sagittal" class="view-tag">Sagittal</div>
        <span class="orient-lbl orient-top" aria-hidden="true">S</span>
        <span class="orient-lbl orient-bottom" aria-hidden="true">I</span>
        <span class="orient-lbl orient-left" aria-hidden="true">P</span>
        <span class="orient-lbl orient-right" aria-hidden="true">A</span>
      </div>
    </main>
  </div>
</div>

<script>
'use strict';
const sceneData=__SCENE_DATA__;

/* ---- Vector and matrix math (column-major 4x4 for WebGL, row-major 4x4 for NIfTI affines) ---- */
function sub(a,b){return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function add(a,b){return [a[0]+b[0],a[1]+b[1],a[2]+b[2]];}
function scale(v,s){return [v[0]*s,v[1]*s,v[2]*s];}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function vlen(v){return Math.hypot(v[0],v[1],v[2]);}
function normalize(v){const n=vlen(v);return n>1e-12?[v[0]/n,v[1]/n,v[2]/n]:[0,0,1];}
function clamp(v,lo,hi){return v<lo?lo:(v>hi?hi:v);}

function rotateAroundAxis(v,axis,angle){
  const k=normalize(axis);
  const c=Math.cos(angle),s=Math.sin(angle);
  const kxv=cross(k,v),kdv=dot(k,v);
  return [
    v[0]*c+kxv[0]*s+k[0]*kdv*(1-c),
    v[1]*c+kxv[1]*s+k[1]*kdv*(1-c),
    v[2]*c+kxv[2]*s+k[2]*kdv*(1-c)
  ];
}

function mulMat4(a,b){
  const out=new Float32Array(16);
  for(let c=0;c<4;c++){
    for(let r=0;r<4;r++){
      out[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
    }
  }
  return out;
}

function perspective(fovyRad,aspect,near,far){
  const f=1/Math.tan(fovyRad/2),nf=1/(near-far);
  return new Float32Array([
    f/aspect,0,0,0,
    0,f,0,0,
    0,0,(far+near)*nf,-1,
    0,0,2*far*near*nf,0
  ]);
}

function orthographic(halfW,halfH,near,far){
  const nf=1/(near-far);
  return new Float32Array([
    1/halfW,0,0,0,
    0,1/halfH,0,0,
    0,0,2*nf,0,
    0,0,(far+near)*nf,1
  ]);
}

function lookAt(eye,target,up){
  const z=normalize(sub(eye,target));
  let x=cross(up,z);
  if(vlen(x)<1e-8){
    const fallback=Math.abs(z[2])<0.9?[0,0,1]:[0,1,0];
    x=cross(fallback,z);
  }
  x=normalize(x);
  const y=normalize(cross(z,x));
  return new Float32Array([
    x[0],y[0],z[0],0,
    x[1],y[1],z[1],0,
    x[2],y[2],z[2],0,
    -dot(x,eye),-dot(y,eye),-dot(z,eye),1
  ]);
}

function applyAffine(m,p){
  return [
    m[0][0]*p[0]+m[0][1]*p[1]+m[0][2]*p[2]+m[0][3],
    m[1][0]*p[0]+m[1][1]*p[1]+m[1][2]*p[2]+m[1][3],
    m[2][0]*p[0]+m[2][1]*p[1]+m[2][2]*p[2]+m[2][3]
  ];
}

function cameraFrameFromAffine(affine,sliceAxis,viewSign,viewUpAxis,radiological){
  const signX=radiological?-1:1;
  const cols=[
    [signX*affine[0][0],affine[1][0],affine[2][0]],
    [signX*affine[0][1],affine[1][1],affine[2][1]],
    [signX*affine[0][2],affine[1][2],affine[2][2]]
  ];
  const inPlane=[0,1,2].filter(a=>a!==sliceAxis);
  let dir=cross(cols[inPlane[0]],cols[inPlane[1]]);
  const pref=scale(cols[sliceAxis],viewSign);
  if(dot(dir,pref)<0) dir=scale(dir,-1);
  dir=normalize(dir);
  let up=cols[viewUpAxis];
  up=sub(up,scale(dir,dot(up,dir)));
  up=normalize(up);
  const right=normalize(cross(up,dir));
  return {dir,up,right};
}

const EYE4=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
const VIEW_SPECS={
  axial:{name:'axial',axis:2,uAxis:0,vAxis:1,viewSign:1,viewUpAxis:1,radiological:true},
  coronal:{name:'coronal',axis:1,uAxis:0,vAxis:2,viewSign:-1,viewUpAxis:2,radiological:true},
  sagittal:{name:'sagittal',axis:0,uAxis:1,vAxis:2,viewSign:1,viewUpAxis:2,radiological:false}
};
const VIEW_ORDER=['axial','coronal','sagittal'];
const AXIS_TO_VIEW=['sagittal','coronal','axial'];
const CAMERA_PRESETS={
  A:{dir:[0,1,0],up:[0,0,1]},
  P:{dir:[0,-1,0],up:[0,0,1]},
  L:{dir:[-1,0,0],up:[0,0,1]},
  R:{dir:[1,0,0],up:[0,0,1]},
  S:{dir:[0,0,1],up:[0,1,0]},
  I:{dir:[0,0,-1],up:[0,1,0]}
};
const narrowMq=window.matchMedia('(max-width:860px)');
function isNarrowViewport(){return narrowMq.matches;}
function formatNum(v){
  if(!Number.isFinite(v))return '0';
  const a=Math.abs(v);
  if(a===0)return '0';
  if(a>=1e5||a<1e-2)return v.toExponential(1);
  if(a>=100)return String(Math.round(v));
  if(a>=10)return Number(v.toFixed(1)).toString();
  return Number(v.toFixed(2)).toString();
}

/* ---- WebGL initialization ---- */
const canvas=document.getElementById('canvas');
const errorEl=document.getElementById('error');
const gl=canvas.getContext('webgl',{alpha:false,antialias:true,preserveDrawingBuffer:true});
if(!gl){
  errorEl.textContent='WebGL is unavailable in this browser. Enable hardware acceleration or open this file in a WebGL-capable browser.';
  throw new Error('WebGL unavailable');
}

function compileShader(type,src){
  const sh=gl.createShader(type);
  gl.shaderSource(sh,src);
  gl.compileShader(sh);
  if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS)){
    throw new Error(gl.getShaderInfoLog(sh)||'Shader compilation failed');
  }
  return sh;
}
function createProgram(vs,fs){
  const prog=gl.createProgram();
  gl.attachShader(prog,compileShader(gl.VERTEX_SHADER,vs));
  gl.attachShader(prog,compileShader(gl.FRAGMENT_SHADER,fs));
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS)){
    throw new Error(gl.getProgramInfoLog(prog)||'Program link failed');
  }
  return prog;
}

const lineProg=createProgram(
  'attribute vec3 aPos;attribute vec3 aTan;attribute vec3 aCol;uniform mat4 uVp;varying vec3 vTan;varying vec3 vCol;void main(){vTan=aTan;vCol=aCol;gl_Position=uVp*vec4(aPos,1.0);}',
  'precision mediump float;varying vec3 vTan;varying vec3 vCol;uniform vec3 uViewDir;uniform float uAlpha;void main(){float tdv=clamp(dot(normalize(vTan),normalize(uViewDir)),-1.0,1.0);float cyl=sqrt(max(0.0,1.0-tdv*tdv));float shade=0.58+0.42*cyl;gl_FragColor=vec4(vCol*shade,uAlpha);}'
);
const lineLoc={
  aPos:gl.getAttribLocation(lineProg,'aPos'),
  aTan:gl.getAttribLocation(lineProg,'aTan'),
  aCol:gl.getAttribLocation(lineProg,'aCol'),
  uVp:gl.getUniformLocation(lineProg,'uVp'),
  uViewDir:gl.getUniformLocation(lineProg,'uViewDir'),
  uAlpha:gl.getUniformLocation(lineProg,'uAlpha')
};

const sliceProg=createProgram(
  'attribute vec3 aPos;attribute vec2 aUv;uniform mat4 uVp;varying vec2 vUv;void main(){vUv=aUv;gl_Position=uVp*vec4(aPos,1.0);}',
  'precision mediump float;varying vec2 vUv;uniform sampler2D uTex;uniform float uAlpha;void main(){vec4 texel=texture2D(uTex,vUv);if(texel.a<0.5)discard;gl_FragColor=vec4(texel.rgb,uAlpha);}'
);
const sliceLoc={
  aPos:gl.getAttribLocation(sliceProg,'aPos'),
  aUv:gl.getAttribLocation(sliceProg,'aUv'),
  uVp:gl.getUniformLocation(sliceProg,'uVp'),
  uTex:gl.getUniformLocation(sliceProg,'uTex'),
  uAlpha:gl.getUniformLocation(sliceProg,'uAlpha')
};

const quadPosBuf=gl.createBuffer();
const quadUvBuf=gl.createBuffer();

/* ---- Scene bounds & streamline VBO ---- */
const bounds=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
function includePt(p){
  for(let i=0;i<3;i++){
    if(p[i]<bounds[i])bounds[i]=p[i];
    if(p[i]>bounds[i+3])bounds[i+3]=p[i];
  }
}

let lineVbo=null;
let lineVertexCount=0;
let lineTotalSegs=0;
let exportedColorBuf=null;
const sceneMeta=sceneData.metadata||{};
const initialColorMode=(['default','orientation','local_tangent','scalar'].includes(sceneMeta.color_mode))?sceneMeta.color_mode:'orientation';
const hasScalarLegend=Boolean(sceneMeta.scalar_legend&&Array.isArray(sceneMeta.scalar_legend.stops)&&sceneMeta.scalar_legend.stops.length>=2);
const hasScalarColors=initialColorMode==='scalar'&&(sceneData.streamline_colors||[]).length>0;
const availableColorModes=['local_tangent','orientation','default'];
if(hasScalarColors)availableColorModes.push('scalar');

function buildStreamlineVbo(){
  const lines=sceneData.streamlines||[];
  const colors=sceneData.streamline_colors||[];
  let totalSegs=0;
  for(let i=0;i<lines.length;i++){
    if(lines[i].length>=2)totalSegs+=lines[i].length-1;
  }
  if(totalSegs===0)return;
  lineTotalSegs=totalSegs;
  const pos=new Float32Array(totalSegs*6);
  const tan=new Float32Array(totalSegs*6);
  const col=new Uint8Array(totalSegs*6);
  let pOff=0,cOff=0;
  for(let li=0;li<lines.length;li++){
    const line=lines[li];
    if(line.length<2)continue;
    const rawCol=colors[li];
    const perVert=Array.isArray(rawCol)&&Array.isArray(rawCol[0]);
    const uniCol=perVert?null:(rawCol||[204,204,204]);
    for(let i=0;i<line.length;i++)includePt(line[i]);
    for(let i=1;i<line.length;i++){
      const a=line[i-1],b=line[i];
      let dx=b[0]-a[0],dy=b[1]-a[1],dz=b[2]-a[2];
      const n=Math.hypot(dx,dy,dz);
      if(n>1e-9){dx/=n;dy/=n;dz/=n;}else{dx=0;dy=0;dz=1;}
      pos[pOff]=a[0];pos[pOff+1]=a[1];pos[pOff+2]=a[2];
      pos[pOff+3]=b[0];pos[pOff+4]=b[1];pos[pOff+5]=b[2];
      tan[pOff]=dx;tan[pOff+1]=dy;tan[pOff+2]=dz;
      tan[pOff+3]=dx;tan[pOff+4]=dy;tan[pOff+5]=dz;
      const ca=perVert?(rawCol[i-1]||[204,204,204]):uniCol;
      const cb=perVert?(rawCol[i]||[204,204,204]):uniCol;
      col[cOff]=ca[0];col[cOff+1]=ca[1];col[cOff+2]=ca[2];
      col[cOff+3]=cb[0];col[cOff+4]=cb[1];col[cOff+5]=cb[2];
      pOff+=6;cOff+=6;
    }
  }
  exportedColorBuf=col;
  const pb=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,pb);
  gl.bufferData(gl.ARRAY_BUFFER,pos,gl.STATIC_DRAW);
  const tb=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,tb);
  gl.bufferData(gl.ARRAY_BUFFER,tan,gl.STATIC_DRAW);
  const cb=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,cb);
  gl.bufferData(gl.ARRAY_BUFFER,col,gl.STATIC_DRAW);
  lineVbo={pos:pb,tan:tb,col:cb};
  lineVertexCount=totalSegs*2;
}

function computeStreamlineColors(mode){
  if(mode===initialColorMode&&exportedColorBuf)return exportedColorBuf;
  const col=new Uint8Array(lineTotalSegs*6);
  if(mode==='default'){
    col.fill(204);
    return col;
  }
  const lines=sceneData.streamlines||[];
  let cOff=0;
  if(mode==='orientation'){
    for(let li=0;li<lines.length;li++){
      const line=lines[li];
      const nPts=line.length;
      if(nPts<2)continue;
      const a=line[0],b=line[nPts-1];
      let dx=Math.abs(b[0]-a[0]),dy=Math.abs(b[1]-a[1]),dz=Math.abs(b[2]-a[2]);
      const n=Math.hypot(dx,dy,dz);
      let r=200,g=200,bl=200;
      if(Number.isFinite(n)&&n>1e-12){
        r=Math.round((dx/n)*255);
        g=Math.round((dy/n)*255);
        bl=Math.round((dz/n)*255);
      }
      for(let i=1;i<nPts;i++){
        col[cOff]=r;col[cOff+1]=g;col[cOff+2]=bl;
        col[cOff+3]=r;col[cOff+4]=g;col[cOff+5]=bl;
        cOff+=6;
      }
    }
    return col;
  }
  for(let li=0;li<lines.length;li++){
    const line=lines[li];
    const nPts=line.length;
    if(nPts<2)continue;
    const vRgb=new Uint8Array(nPts*3);
    for(let i=0;i<nPts;i++){
      const p0=line[i===0?0:i-1],p1=line[i===nPts-1?nPts-1:i+1];
      const dx=Math.abs(p1[0]-p0[0]),dy=Math.abs(p1[1]-p0[1]),dz=Math.abs(p1[2]-p0[2]);
      const n=Math.hypot(dx,dy,dz);
      if(Number.isFinite(n)&&n>1e-12){
        vRgb[i*3]=Math.round((dx/n)*255);
        vRgb[i*3+1]=Math.round((dy/n)*255);
        vRgb[i*3+2]=Math.round((dz/n)*255);
      }
    }
    for(let i=1;i<nPts;i++){
      const aOff=(i-1)*3,bOff=i*3;
      col[cOff]=vRgb[aOff];col[cOff+1]=vRgb[aOff+1];col[cOff+2]=vRgb[aOff+2];
      col[cOff+3]=vRgb[bOff];col[cOff+4]=vRgb[bOff+1];col[cOff+5]=vRgb[bOff+2];
      cOff+=6;
    }
  }
  return col;
}

function setColorMode(mode){
  if(!lineVbo||!availableColorModes.includes(mode))return;
  state.colorMode=mode;
  const sel=document.getElementById('bundle-color');
  if(sel&&sel.value!==mode)sel.value=mode;
  gl.bindBuffer(gl.ARRAY_BUFFER,lineVbo.col);
  gl.bufferData(gl.ARRAY_BUFFER,computeStreamlineColors(mode),gl.STATIC_DRAW);
  const legEl=document.getElementById('scalar-legend');
  if(legEl)legEl.hidden=!(mode==='scalar'&&hasScalarLegend);
  draw3D();
}

/* ---- Anatomical volume & dual-mode slicing state ---- */
const volMeta=sceneData.volume||null;
const legacySlices=sceneData.slices||{};
const legacyPos=sceneData.slice_positions||{};
const hasVolume=Boolean(volMeta&&volMeta.data_gzip_b64&&volMeta.shape);
const hasLegacySlices=!hasVolume&&Object.keys(legacySlices).length>0;
const hasAnatomy=hasVolume||hasLegacySlices;

let volBytes=null;
const state={
  ready:false,
  draws:0,
  layout:hasAnatomy?'standard':'3d',
  showStreamlines:true,
  colorMode:initialColorMode,
  bundleOpacity:typeof sceneMeta.bundle_opacity==='number'?clamp(sceneMeta.bundle_opacity,0,1):1.0,
  showSlices:true,
  sliceOpacity:volMeta&&typeof volMeta.opacity==='number'?clamp(volMeta.opacity,0,1):1.0,
  showPlanes:{
    axial:volMeta&&volMeta.show_planes?Boolean(volMeta.show_planes.axial):true,
    coronal:volMeta&&volMeta.show_planes?Boolean(volMeta.show_planes.coronal):true,
    sagittal:volMeta&&volMeta.show_planes?Boolean(volMeta.show_planes.sagittal):true
  },
  showCrosshairs:volMeta&&typeof volMeta.show_crosshairs==='boolean'?volMeta.show_crosshairs:true,
  sliceMode:volMeta?volMeta.slice_mode:'native_voxel',
  linear:volMeta?Boolean(volMeta.linear):false,
  vox:volMeta?volMeta.voxel_index.slice():[0,0,0],
  ras:volMeta?volMeta.ras_point.slice():[0,0,0],
  wl:volMeta&&volMeta.window_level?volMeta.window_level.slice():null,
  autoWl:volMeta&&volMeta.auto_wl_u8?volMeta.auto_wl_u8.slice():null
};

const sliceState={};
for(const name of VIEW_ORDER){
  const tex=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,tex);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([0,0,0,0]));
  sliceState[name]={
    texture:tex,
    corners:null,
    width:1,
    height:1,
    offscreen:document.createElement('canvas'),
    proj:null,
    ready:false
  };
}

function includeVolumeBounds(){
  if(hasVolume){
    const s=volMeta.shape,aff=volMeta.affine;
    for(const x of [-0.5,s[0]-0.5]){
      for(const y of [-0.5,s[1]-0.5]){
        for(const z of [-0.5,s[2]-0.5]){
          includePt(applyAffine(aff,[x,y,z]));
        }
      }
    }
  }else if(hasLegacySlices){
    for(const name of VIEW_ORDER){
      const info=legacyPos[name];
      if(info&&info.corners)info.corners.forEach(includePt);
    }
  }
}

async function decodeGzipBase64(b64){
  const bin=atob(b64);
  const bytes=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
  if(typeof DecompressionStream==='undefined'){
    throw new Error('DecompressionStream unavailable');
  }
  const ds=new DecompressionStream('gzip');
  const writer=ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const chunks=[];
  const reader=ds.readable.getReader();
  let total=0;
  for(;;){
    const {value,done}=await reader.read();
    if(done)break;
    chunks.push(value);
    total+=value.byteLength;
  }
  const out=new Uint8Array(total);
  let off=0;
  for(const chunk of chunks){
    out.set(chunk,off);
    off+=chunk.byteLength;
  }
  return out;
}

function worldAxisSegmentBounds(point,axisIndex){
  const s=volMeta.shape,inv=volMeta.inv_affine;
  const v0=applyAffine(inv,point);
  const dv=[inv[0][axisIndex],inv[1][axisIndex],inv[2][axisIndex]];
  let tMin=-Infinity,tMax=Infinity;
  for(let k=0;k<3;k++){
    const lo=0,hi=s[k]-1,step=dv[k];
    if(Math.abs(step)<=1e-12){
      if(v0[k]<lo-1e-6||v0[k]>hi+1e-6)return null;
      continue;
    }
    let a=(lo-v0[k])/step,b=(hi-v0[k])/step;
    if(a>b){const t=a;a=b;b=t;}
    if(a>tMin)tMin=a;
    if(b<tMax)tMax=b;
  }
  if(!Number.isFinite(tMin)||!Number.isFinite(tMax)||tMin>tMax)return null;
  return [point[axisIndex]+tMin,point[axisIndex]+tMax];
}

function rasToClampedVoxel(rasPt){
  const v=applyAffine(volMeta.inv_affine,rasPt);
  const s=volMeta.shape;
  return [
    clamp(Math.round(v[0]),0,s[0]-1),
    clamp(Math.round(v[1]),0,s[1]-1),
    clamp(Math.round(v[2]),0,s[2]-1)
  ];
}

function applyWlByte(val){
  if(!state.wl)return val;
  const w=Math.max(state.wl[0],1e-4),lo=state.wl[1]-w*0.5;
  const t=(val-lo)/w;
  return t<=0?0:(t>=1?255:Math.round(t*255));
}

function sampleVolumeLinear(fx,fy,fz,ch){
  const nx=volMeta.shape[0],ny=volMeta.shape[1],nz=volMeta.shape[2],nc=volMeta.channels;
  const cx=clamp(fx,0,nx-1),cy=clamp(fy,0,ny-1),cz=clamp(fz,0,nz-1);
  const x0=Math.floor(cx),y0=Math.floor(cy),z0=Math.floor(cz);
  const x1=Math.min(x0+1,nx-1),y1=Math.min(y0+1,ny-1),z1=Math.min(z0+1,nz-1);
  const tx=cx-x0,ty=cy-y0,tz=cz-z0;
  const sY=nz*nc,sX=ny*sY;
  const i000=x0*sX+y0*sY+z0*nc+ch,i100=x1*sX+y0*sY+z0*nc+ch;
  const i010=x0*sX+y1*sY+z0*nc+ch,i110=x1*sX+y1*sY+z0*nc+ch;
  const i001=x0*sX+y0*sY+z1*nc+ch,i101=x1*sX+y0*sY+z1*nc+ch;
  const i011=x0*sX+y1*sY+z1*nc+ch,i111=x1*sX+y1*sY+z1*nc+ch;
  const c00=volBytes[i000]*(1-tx)+volBytes[i100]*tx;
  const c10=volBytes[i010]*(1-tx)+volBytes[i110]*tx;
  const c01=volBytes[i001]*(1-tx)+volBytes[i101]*tx;
  const c11=volBytes[i011]*(1-tx)+volBytes[i111]*tx;
  const c0=c00*(1-ty)+c10*ty;
  const c1=c01*(1-ty)+c11*ty;
  return c0*(1-tz)+c1*tz;
}

function updateVolumeSlice(name){
  if(!volBytes)return;
  const spec=VIEW_SPECS[name];
  const st=sliceState[name];
  const nx=volMeta.shape[0],ny=volMeta.shape[1],nz=volMeta.shape[2],nc=volMeta.channels;
  const sY=nz*nc,sX=ny*sY;
  let nu,nv,rgba,corners;

  if(state.sliceMode==='world_ras'&&volMeta.is_oblique){
    const rMin=volMeta.ras_bounds[0],rMax=volMeta.ras_bounds[1];
    const steps=volMeta.ras_steps;
    const maxSz=volMeta.max_reslice_size||256;
    const spanU=Math.max(rMax[spec.uAxis]-rMin[spec.uAxis],1e-6);
    const spanV=Math.max(rMax[spec.vAxis]-rMin[spec.vAxis],1e-6);
    nu=clamp(Math.ceil(spanU/Math.max(steps[spec.uAxis],1e-4)),1,maxSz);
    nv=clamp(Math.ceil(spanV/Math.max(steps[spec.vAxis],1e-4)),1,maxSz);
    const du=spanU/nu,dv=spanV/nv;
    const inv=volMeta.inv_affine;
    const w0=[0,0,0];
    w0[spec.uAxis]=rMin[spec.uAxis]+0.5*du;
    w0[spec.vAxis]=rMin[spec.vAxis]+0.5*dv;
    w0[spec.axis]=state.ras[spec.axis];
    const v0=applyAffine(inv,w0);
    const dux=inv[0][spec.uAxis]*du,duy=inv[1][spec.uAxis]*du,duz=inv[2][spec.uAxis]*du;
    const dvx=inv[0][spec.vAxis]*dv,dvy=inv[1][spec.vAxis]*dv,dvz=inv[2][spec.vAxis]*dv;
    rgba=new Uint8ClampedArray(nu*nv*4);
    const linear=state.linear;
    const hx=nx-0.5,hy=ny-0.5,hz=nz-0.5;
    let outIdx=0;
    for(let iv=0;iv<nv;iv++){
      let fx=v0[0]+iv*dvx,fy=v0[1]+iv*dvy,fz=v0[2]+iv*dvz;
      for(let iu=0;iu<nu;iu++){
        if(fx>=-0.5&&fx<=hx&&fy>=-0.5&&fy<=hy&&fz>=-0.5&&fz<=hz){
          if(nc===3){
            if(linear){
              rgba[outIdx]=Math.round(sampleVolumeLinear(fx,fy,fz,0));
              rgba[outIdx+1]=Math.round(sampleVolumeLinear(fx,fy,fz,1));
              rgba[outIdx+2]=Math.round(sampleVolumeLinear(fx,fy,fz,2));
            }else{
              const ix=clamp(Math.round(fx),0,nx-1),iy=clamp(Math.round(fy),0,ny-1),iz=clamp(Math.round(fz),0,nz-1);
              const idx=ix*sX+iy*sY+iz*3;
              rgba[outIdx]=volBytes[idx];rgba[outIdx+1]=volBytes[idx+1];rgba[outIdx+2]=volBytes[idx+2];
            }
          }else{
            let val;
            if(linear){
              val=sampleVolumeLinear(fx,fy,fz,0);
            }else{
              const ix=clamp(Math.round(fx),0,nx-1),iy=clamp(Math.round(fy),0,ny-1),iz=clamp(Math.round(fz),0,nz-1);
              val=volBytes[ix*sX+iy*sY+iz];
            }
            const g=applyWlByte(val);
            rgba[outIdx]=g;rgba[outIdx+1]=g;rgba[outIdx+2]=g;
          }
          rgba[outIdx+3]=255;
        }
        outIdx+=4;
        fx+=dux;fy+=duy;fz+=duz;
      }
    }
    const u0=rMin[spec.uAxis],u1=rMax[spec.uAxis],vMin=rMin[spec.vAxis],vMax=rMax[spec.vAxis];
    const mk=(uu,vv)=>{const p=[0,0,0];p[spec.uAxis]=uu;p[spec.vAxis]=vv;p[spec.axis]=state.ras[spec.axis];return p;};
    corners=[mk(u0,vMin),mk(u1,vMin),mk(u1,vMax),mk(u0,vMax)];
  }else{
    nu=volMeta.shape[spec.uAxis];
    nv=volMeta.shape[spec.vAxis];
    const sliceIdx=state.vox[spec.axis];
    rgba=new Uint8ClampedArray(nu*nv*4);
    let outIdx=0;
    const coord=[0,0,0];
    coord[spec.axis]=sliceIdx;
    for(let iv=0;iv<nv;iv++){
      coord[spec.vAxis]=iv;
      for(let iu=0;iu<nu;iu++){
        coord[spec.uAxis]=iu;
        const base=coord[0]*sX+coord[1]*sY+coord[2]*nc;
        if(nc===3){
          rgba[outIdx]=volBytes[base];
          rgba[outIdx+1]=volBytes[base+1];
          rgba[outIdx+2]=volBytes[base+2];
        }else{
          const g=applyWlByte(volBytes[base]);
          rgba[outIdx]=g;rgba[outIdx+1]=g;rgba[outIdx+2]=g;
        }
        rgba[outIdx+3]=255;
        outIdx+=4;
      }
    }
    const mk=(uu,vv)=>{const p=[0,0,0];p[spec.uAxis]=uu;p[spec.vAxis]=vv;p[spec.axis]=sliceIdx;return applyAffine(volMeta.affine,p);};
    corners=[mk(-0.5,-0.5),mk(nu-0.5,-0.5),mk(nu-0.5,nv-0.5),mk(-0.5,nv-0.5)];
  }

  st.width=nu;st.height=nv;st.corners=corners;st.ready=true;
  const off=st.offscreen;
  if(off.width!==nu||off.height!==nv){off.width=nu;off.height=nv;}
  off.getContext('2d').putImageData(new ImageData(rgba,nu,nv),0,0);

  gl.bindTexture(gl.TEXTURE_2D,st.texture);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
  const filt=state.linear?gl.LINEAR:gl.NEAREST;
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,filt);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filt);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,nu,nv,0,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
}

function updateAllSlices(){
  if(hasVolume&&volBytes){
    for(const name of VIEW_ORDER)updateVolumeSlice(name);
  }
}

function loadLegacySlices(){
  const promises=[];
  for(const name of VIEW_ORDER){
    const src=legacySlices[name],info=legacyPos[name];
    if(!src||!info)continue;
    const st=sliceState[name];
    st.corners=info.corners;
    promises.push(new Promise(resolve=>{
      const img=new Image();
      img.onload=()=>{
        st.width=img.naturalWidth||1;
        st.height=img.naturalHeight||1;
        st.offscreen.width=st.width;
        st.offscreen.height=st.height;
        st.offscreen.getContext('2d').drawImage(img,0,0);
        gl.bindTexture(gl.TEXTURE_2D,st.texture);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
        st.ready=true;
        resolve();
      };
      img.onerror=()=>resolve();
      img.src=src;
    }));
  }
  return Promise.all(promises);
}

/* ---- 3D Trackball camera (vtkInteractorStyleTrackballCamera parity) ---- */
let sceneCenter=[0,0,0];
let sceneRadius=1;
const camera={
  position:[0,100,0],
  focalPoint:[0,0,0],
  viewUp:[0,0,1],
  viewAngle:30,
  parallel:false,
  parallelScale:50
};
let initialCamera=null;

function initCameraFromBounds(){
  if(!Number.isFinite(bounds[0])){
    bounds.splice(0,6,-50,-50,-50,50,50,50);
  }
  sceneCenter=[
    0.5*(bounds[0]+bounds[3]),
    0.5*(bounds[1]+bounds[4]),
    0.5*(bounds[2]+bounds[5])
  ];
  const extX=bounds[3]-bounds[0],extY=bounds[4]-bounds[1],extZ=bounds[5]-bounds[2];
  sceneRadius=Math.max(0.5*Math.hypot(extX,extY,extZ),1);
  const maxExt=Math.max(extX,extY,extZ,1);
  const defaultDist=maxExt*2.2;
  const saved=sceneData.camera;
  if(saved&&Array.isArray(saved.position)&&Array.isArray(saved.focal_point)&&Array.isArray(saved.view_up)){
    camera.position=saved.position.slice();
    camera.focalPoint=saved.focal_point.slice();
    camera.viewUp=normalize(saved.view_up);
    camera.viewAngle=typeof saved.view_angle==='number'&&saved.view_angle>1&&saved.view_angle<170?saved.view_angle:30;
    camera.parallel=Boolean(saved.parallel_projection);
    const d=Math.max(vlen(sub(camera.position,camera.focalPoint)),1e-3);
    camera.parallelScale=typeof saved.parallel_scale==='number'&&saved.parallel_scale>0?saved.parallel_scale:d*Math.tan(camera.viewAngle*Math.PI/360);
  }else{
    camera.focalPoint=sceneCenter.slice();
    camera.position=[sceneCenter[0],sceneCenter[1]+defaultDist,sceneCenter[2]];
    camera.viewUp=[0,0,1];
    camera.viewAngle=30;
    camera.parallel=false;
    camera.parallelScale=defaultDist*Math.tan(camera.viewAngle*Math.PI/360);
  }
  initialCamera={
    position:camera.position.slice(),
    focalPoint:camera.focalPoint.slice(),
    viewUp:camera.viewUp.slice(),
    viewAngle:camera.viewAngle,
    parallel:camera.parallel,
    parallelScale:camera.parallelScale
  };
}

function getCameraBasis(){
  const offset=sub(camera.position,camera.focalPoint);
  const distance=Math.max(vlen(offset),1e-6);
  const zAxis=scale(offset,1/distance);
  let xAxis=cross(camera.viewUp,zAxis);
  if(vlen(xAxis)<1e-8){
    const fb=Math.abs(zAxis[2])<0.9?[0,0,1]:[0,1,0];
    xAxis=cross(fb,zAxis);
  }
  xAxis=normalize(xAxis);
  const yAxis=normalize(cross(zAxis,xAxis));
  return {offset,distance,xAxis,yAxis,zAxis};
}

function rotateTrackball(dx,dy){
  const w=Math.max(canvas.clientWidth,1),h=Math.max(canvas.clientHeight,1);
  const {offset,xAxis,yAxis}=getCameraBasis();
  const azAngle=-dx*(200/w)*(Math.PI/180);
  const elAngle=-dy*(200/h)*(Math.PI/180);
  let newOff=rotateAroundAxis(offset,yAxis,azAngle);
  let newUp=yAxis;
  const rx=normalize(rotateAroundAxis(xAxis,yAxis,azAngle));
  newOff=rotateAroundAxis(newOff,rx,elAngle);
  newUp=rotateAroundAxis(newUp,rx,elAngle);
  const zNew=normalize(newOff);
  const xNew=normalize(cross(newUp,zNew));
  camera.position=add(camera.focalPoint,newOff);
  camera.viewUp=normalize(cross(zNew,xNew));
}

function panCamera(dx,dy){
  const h=Math.max(canvas.clientHeight,1);
  const {distance,xAxis,yAxis}=getCameraBasis();
  const halfH=camera.parallel?camera.parallelScale:distance*Math.tan(camera.viewAngle*Math.PI/360);
  const worldPerPx=(2*halfH)/h;
  const delta=add(scale(xAxis,-dx*worldPerPx),scale(yAxis,dy*worldPerPx));
  camera.position=add(camera.position,delta);
  camera.focalPoint=add(camera.focalPoint,delta);
}

function dollyCamera(factor){
  if(!Number.isFinite(factor)||factor<=0)return;
  if(camera.parallel){
    camera.parallelScale=clamp(camera.parallelScale/factor,sceneRadius*0.02,sceneRadius*50);
  }else{
    const {offset,distance}=getCameraBasis();
    const nextDist=clamp(distance/factor,sceneRadius*0.05,sceneRadius*40);
    camera.position=add(camera.focalPoint,scale(offset,nextDist/distance));
  }
}

function rollCamera(dAngle){
  const {zAxis,yAxis}=getCameraBasis();
  camera.viewUp=normalize(rotateAroundAxis(yAxis,zAxis,dAngle));
}

function setCameraDirection(dir,up){
  const {distance}=getCameraBasis();
  const d=normalize(dir);
  camera.position=add(camera.focalPoint,scale(d,distance));
  camera.viewUp=normalize(up);
  draw3D();
}

function setParallelProjection(parallel){
  const next=Boolean(parallel);
  if(camera.parallel===next)return;
  const {offset,distance}=getCameraBasis();
  const tanHalf=Math.tan(camera.viewAngle*Math.PI/360);
  if(next){
    camera.parallelScale=distance*tanHalf;
  }else{
    const nextDist=Math.max(camera.parallelScale/tanHalf,sceneRadius*0.05);
    camera.position=add(camera.focalPoint,scale(offset,nextDist/distance));
  }
  camera.parallel=next;
  syncProjectionButton();
  draw3D();
}

function resetCamera(){
  camera.position=initialCamera.position.slice();
  camera.focalPoint=initialCamera.focalPoint.slice();
  camera.viewUp=initialCamera.viewUp.slice();
  camera.viewAngle=initialCamera.viewAngle;
  camera.parallel=initialCamera.parallel;
  camera.parallelScale=initialCamera.parallelScale;
  syncProjectionButton();
  draw3D();
}

/* ---- 3D slice quadrant splitting for artifact-free translucent blending ---- */
function lerp3(a,b,t){return [a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t];}
function bilerp(c,u,v){
  const bot=lerp3(c[0],c[1],u);
  const top=lerp3(c[3],c[2],u);
  return lerp3(bot,top,v);
}

function sliceSplitUv(name){
  if(!hasVolume)return [0.5,0.5];
  const spec=VIEW_SPECS[name];
  if(state.sliceMode==='world_ras'&&volMeta.is_oblique){
    const rMin=volMeta.ras_bounds[0],rMax=volMeta.ras_bounds[1];
    const u=(state.ras[spec.uAxis]-rMin[spec.uAxis])/Math.max(rMax[spec.uAxis]-rMin[spec.uAxis],1e-6);
    const v=(state.ras[spec.vAxis]-rMin[spec.vAxis])/Math.max(rMax[spec.vAxis]-rMin[spec.vAxis],1e-6);
    return [clamp(u,0,1),clamp(v,0,1)];
  }
  const u=(state.vox[spec.uAxis]+0.5)/volMeta.shape[spec.uAxis];
  const v=(state.vox[spec.vAxis]+0.5)/volMeta.shape[spec.vAxis];
  return [clamp(u,0,1),clamp(v,0,1)];
}

function collectSliceQuads(splitForBlend){
  const quads=[];
  for(const name of VIEW_ORDER){
    if(!state.showPlanes[name])continue;
    const st=sliceState[name];
    if(!st.ready||!st.corners)continue;
    const c=st.corners;
    if(!splitForBlend){
      quads.push({texture:st.texture,pts:[c[0],c[1],c[2],c[3]],uvs:[[0,0],[1,0],[1,1],[0,1]]});
      continue;
    }
    const [su,sv]=sliceSplitUv(name);
    const uStops=su>0.01&&su<0.99?[0,su,1]:[0,1];
    const vStops=sv>0.01&&sv<0.99?[0,sv,1]:[0,1];
    for(let iv=0;iv<vStops.length-1;iv++){
      for(let iu=0;iu<uStops.length-1;iu++){
        const u0=uStops[iu],u1=uStops[iu+1],v0=vStops[iv],v1=vStops[iv+1];
        quads.push({
          texture:st.texture,
          pts:[bilerp(c,u0,v0),bilerp(c,u1,v0),bilerp(c,u1,v1),bilerp(c,u0,v1)],
          uvs:[[u0,v0],[u1,v0],[u1,v1],[u0,v1]]
        });
      }
    }
  }
  return quads;
}

function drawSliceQuads(vp,quads,alpha){
  gl.useProgram(sliceProg);
  gl.uniformMatrix4fv(sliceLoc.uVp,false,vp);
  gl.uniform1f(sliceLoc.uAlpha,alpha);
  gl.uniform1i(sliceLoc.uTex,0);
  gl.activeTexture(gl.TEXTURE0);
  for(const q of quads){
    const p=q.pts,u=q.uvs;
    const posArr=new Float32Array([
      p[0][0],p[0][1],p[0][2],p[1][0],p[1][1],p[1][2],p[2][0],p[2][1],p[2][2],
      p[0][0],p[0][1],p[0][2],p[2][0],p[2][1],p[2][2],p[3][0],p[3][1],p[3][2]
    ]);
    const uvArr=new Float32Array([
      u[0][0],u[0][1],u[1][0],u[1][1],u[2][0],u[2][1],
      u[0][0],u[0][1],u[2][0],u[2][1],u[3][0],u[3][1]
    ]);
    gl.bindTexture(gl.TEXTURE_2D,q.texture);
    gl.bindBuffer(gl.ARRAY_BUFFER,quadPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER,posArr,gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(sliceLoc.aPos);
    gl.vertexAttribPointer(sliceLoc.aPos,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,quadUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER,uvArr,gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(sliceLoc.aUv);
    gl.vertexAttribPointer(sliceLoc.aUv,2,gl.FLOAT,false,0,0);
    gl.drawArrays(gl.TRIANGLES,0,6);
  }
}

function drawStreamlines(vp,viewDir,alpha){
  if(!lineVbo||lineVertexCount===0||!state.showStreamlines||alpha<=0)return;
  gl.useProgram(lineProg);
  gl.uniformMatrix4fv(lineLoc.uVp,false,vp);
  gl.uniform3f(lineLoc.uViewDir,viewDir[0],viewDir[1],viewDir[2]);
  gl.uniform1f(lineLoc.uAlpha,alpha);
  gl.bindBuffer(gl.ARRAY_BUFFER,lineVbo.pos);
  gl.enableVertexAttribArray(lineLoc.aPos);
  gl.vertexAttribPointer(lineLoc.aPos,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,lineVbo.tan);
  gl.enableVertexAttribArray(lineLoc.aTan);
  gl.vertexAttribPointer(lineLoc.aTan,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,lineVbo.col);
  gl.enableVertexAttribArray(lineLoc.aCol);
  gl.vertexAttribPointer(lineLoc.aCol,3,gl.UNSIGNED_BYTE,true,0,0);
  gl.drawArrays(gl.LINES,0,lineVertexCount);
}

/* ---- 3D Orientation Cube (Canvas2D synchronized with camera) ---- */
const cubeCanvas=document.getElementById('orient-cube');
const cubeCtx=cubeCanvas.getContext('2d');
const CUBE_FACES=[
  {key:'R',n:[1,0,0],u:[0,1,0],v:[0,0,1]},
  {key:'L',n:[-1,0,0],u:[0,-1,0],v:[0,0,1]},
  {key:'A',n:[0,1,0],u:[-1,0,0],v:[0,0,1]},
  {key:'P',n:[0,-1,0],u:[1,0,0],v:[0,0,1]},
  {key:'S',n:[0,0,1],u:[1,0,0],v:[0,1,0]},
  {key:'I',n:[0,0,-1],u:[1,0,0],v:[0,-1,0]}
];
let renderedCubeFaces=[];
let hoveredCubeFace=null;

function drawOrientationCube(basis){
  const w=cubeCanvas.width,h=cubeCanvas.height;
  cubeCtx.clearRect(0,0,w,h);
  const cx=w*0.5,cy=h*0.5,sz=w*0.26;
  const proj=(p)=>[cx+dot(p,basis.xAxis)*sz,cy-dot(p,basis.yAxis)*sz,dot(p,basis.zAxis)];
  renderedCubeFaces=[];
  for(const face of CUBE_FACES){
    const depth=dot(face.n,basis.zAxis);
    if(depth<=0.02)continue;
    const pts=[
      proj(add(add(face.n,scale(face.u,-1)),scale(face.v,-1))),
      proj(add(add(face.n,scale(face.u,1)),scale(face.v,-1))),
      proj(add(add(face.n,scale(face.u,1)),scale(face.v,1))),
      proj(add(add(face.n,scale(face.u,-1)),scale(face.v,1)))
    ];
    renderedCubeFaces.push({face,depth,pts,center:proj(face.n)});
  }
  renderedCubeFaces.sort((a,b)=>a.depth-b.depth);
  const accentHighlight=getComputedStyle(document.documentElement).getPropertyValue('--highlight').trim()||'#267bb9';
  for(const item of renderedCubeFaces){
    const p=item.pts;
    cubeCtx.beginPath();
    cubeCtx.moveTo(p[0][0],p[0][1]);
    cubeCtx.lineTo(p[1][0],p[1][1]);
    cubeCtx.lineTo(p[2][0],p[2][1]);
    cubeCtx.lineTo(p[3][0],p[3][1]);
    cubeCtx.closePath();
    const isHov=hoveredCubeFace===item.face.key;
    const shade=Math.round(58+item.depth*34);
    cubeCtx.fillStyle=isHov?accentHighlight:`rgb(${shade},${shade},${shade})`;
    cubeCtx.fill();
    cubeCtx.strokeStyle='#cfcfcf';
    cubeCtx.lineWidth=1.5;
    cubeCtx.stroke();
    cubeCtx.fillStyle=isHov?'#ffffff':'#f0f0f0';
    cubeCtx.font='600 22px system-ui,sans-serif';
    cubeCtx.textAlign='center';
    cubeCtx.textBaseline='middle';
    cubeCtx.fillText(item.face.key,item.center[0],item.center[1]);
  }
}

function hitTestCubeFace(clientX,clientY){
  const rect=cubeCanvas.getBoundingClientRect();
  const px=(clientX-rect.left)*(cubeCanvas.width/Math.max(rect.width,1));
  const py=(clientY-rect.top)*(cubeCanvas.height/Math.max(rect.height,1));
  for(let i=renderedCubeFaces.length-1;i>=0;i--){
    const pts=renderedCubeFaces[i].pts;
    let inside=false;
    for(let a=0,b=pts.length-1;a<pts.length;b=a++){
      const xi=pts[a][0],yi=pts[a][1],xj=pts[b][0],yj=pts[b][1];
      if(((yi>py)!==(yj>py))&&(px<(xj-xi)*(py-yi)/(yj-yi+1e-9)+xi))inside=!inside;
    }
    if(inside)return renderedCubeFaces[i].face.key;
  }
  return null;
}

/* ---- Main 3D WebGL draw ---- */
gl.enable(gl.DEPTH_TEST);
gl.enable(gl.BLEND);
gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
gl.clearColor(0.102,0.102,0.102,1);

function draw3D(){
  const dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.max(1,Math.floor(canvas.clientWidth*dpr));
  const h=Math.max(1,Math.floor(canvas.clientHeight*dpr));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h);
  gl.depthMask(true);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);

  const basis=getCameraBasis();
  const distToCenter=dot(sub(sceneCenter,camera.position),scale(basis.zAxis,-1));
  const near=camera.parallel?Math.max(0.1,distToCenter-sceneRadius*2.5):Math.max(distToCenter-sceneRadius*1.6,Math.max(0.1,basis.distance*0.005));
  const far=Math.max(near+10,distToCenter+sceneRadius*2.6);
  const aspect=w/h;
  const proj=camera.parallel?orthographic(camera.parallelScale*aspect,camera.parallelScale,near,far):perspective(camera.viewAngle*Math.PI/180,aspect,near,far);
  const vp=mulMat4(proj,lookAt(camera.position,camera.focalPoint,basis.yAxis));

  const drawSlicesNow=hasAnatomy&&state.showSlices&&state.sliceOpacity>0;
  const drawLinesNow=Boolean(lineVbo&&lineVertexCount>0&&state.showStreamlines&&state.bundleOpacity>0);
  const slicesOpaque=state.sliceOpacity>=0.999;
  const linesOpaque=state.bundleOpacity>=0.999;

  if(drawSlicesNow&&slicesOpaque){
    gl.depthMask(true);
    drawSliceQuads(vp,collectSliceQuads(false),1.0);
  }
  if(drawLinesNow&&linesOpaque){
    gl.depthMask(true);
    drawStreamlines(vp,basis.zAxis,1.0);
  }
  if(drawSlicesNow&&!slicesOpaque){
    const quads=collectSliceQuads(true);
    const fwd=scale(basis.zAxis,-1);
    quads.sort((a,b)=>{
      const ca=scale(add(add(a.pts[0],a.pts[1]),add(a.pts[2],a.pts[3])),0.25);
      const cb=scale(add(add(b.pts[0],b.pts[1]),add(b.pts[2],b.pts[3])),0.25);
      return dot(sub(cb,camera.position),fwd)-dot(sub(ca,camera.position),fwd);
    });
    gl.depthMask(false);
    drawSliceQuads(vp,quads,state.sliceOpacity);
  }
  if(drawLinesNow&&!linesOpaque){
    gl.depthMask(false);
    drawStreamlines(vp,basis.zAxis,state.bundleOpacity);
  }
  gl.depthMask(true);
  drawOrientationCube(basis);
  syncCameraPresetButtons(basis);
  state.draws++;
}

/* ---- 2D Orthogonal Views (Radiological X-mirror, exact oblique parallelogram, crosshairs) ---- */
function volumeCorners3D(){
  if(hasVolume){
    const s=volMeta.shape,aff=volMeta.affine,pts=[];
    for(const x of [-0.5,s[0]-0.5]){
      for(const y of [-0.5,s[1]-0.5]){
        for(const z of [-0.5,s[2]-0.5]){
          pts.push(applyAffine(aff,[x,y,z]));
        }
      }
    }
    return pts;
  }
  const pts=[];
  for(const name of VIEW_ORDER){
    const st=sliceState[name];
    if(st.corners)pts.push(...st.corners);
  }
  return pts;
}

function draw2DView(name){
  if(!hasAnatomy||state.layout==='3d')return;
  const cEl=document.getElementById('slice-'+name);
  const st=sliceState[name];
  if(!cEl||!st.ready||!st.corners)return;
  const dpr=Math.min(window.devicePixelRatio||1,2);
  const cw=Math.max(1,Math.floor(cEl.clientWidth*dpr));
  const ch=Math.max(1,Math.floor(cEl.clientHeight*dpr));
  if(cEl.width!==cw||cEl.height!==ch){cEl.width=cw;cEl.height=ch;}
  const ctx=cEl.getContext('2d');
  ctx.setTransform(1,0,0,1,0,0);
  ctx.fillStyle='#000000';
  ctx.fillRect(0,0,cw,ch);
  if(!state.showSlices){
    ctx.fillStyle='#8e8e8e';
    ctx.font=`500 ${Math.round(12*dpr)}px system-ui,sans-serif`;
    ctx.textAlign='center';
    ctx.textBaseline='middle';
    ctx.fillText('Slices hidden',cw*0.5,ch*0.5);
    return;
  }

  const spec=VIEW_SPECS[name];
  const worldMode=hasVolume&&state.sliceMode==='world_ras'&&volMeta.is_oblique;
  const modeAffine=worldMode?EYE4:(hasVolume?volMeta.affine:EYE4);
  const frame=cameraFrameFromAffine(modeAffine,spec.axis,spec.viewSign,spec.viewUpAxis,spec.radiological);
  const proj2=(p)=>{
    const pd=spec.radiological?[-p[0],p[1],p[2]]:p;
    return [dot(pd,frame.right),dot(pd,frame.up)];
  };

  const refPts=volumeCorners3D();
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  for(const pt of refPts){
    const [sx,sy]=proj2(pt);
    if(sx<minX)minX=sx;if(sx>maxX)maxX=sx;
    if(sy<minY)minY=sy;if(sy>maxY)maxY=sy;
  }
  const spanX=Math.max(maxX-minX,1e-6),spanY=Math.max(maxY-minY,1e-6);
  const pad=0.90;
  const sc=Math.min((cw*pad)/spanX,(ch*pad)/spanY);
  const midX=0.5*(minX+maxX),midY=0.5*(minY+maxY);
  const toPx=(sx,sy)=>[cw*0.5+(sx-midX)*sc,ch*0.5-(sy-midY)*sc];

  const c=st.corners;
  const p0=toPx(...proj2(c[0]));
  const p1=toPx(...proj2(c[1]));
  const p3=toPx(...proj2(c[3]));
  const a=(p1[0]-p0[0])/st.width,b=(p1[1]-p0[1])/st.width;
  const cc=(p3[0]-p0[0])/st.height,d=(p3[1]-p0[1])/st.height;
  st.proj={p0,a,b,c:cc,d,width:st.width,height:st.height,dpr};

  ctx.save();
  ctx.imageSmoothingEnabled=state.linear;
  ctx.setTransform(a,b,cc,d,p0[0],p0[1]);
  ctx.drawImage(st.offscreen,0,0);
  ctx.restore();

  if(state.showCrosshairs&&hasVolume){
    let l1a,l1b,l2a,l2b;
    if(worldMode){
      const rMin=volMeta.ras_bounds[0],rMax=volMeta.ras_bounds[1];
      const [rx,ry,rz]=state.ras;
      if(name==='axial'){
        l1a=[rx,rMin[1],rz];l1b=[rx,rMax[1],rz];
        l2a=[rMin[0],ry,rz];l2b=[rMax[0],ry,rz];
      }else if(name==='coronal'){
        l1a=[rx,ry,rMin[2]];l1b=[rx,ry,rMax[2]];
        l2a=[rMin[0],ry,rz];l2b=[rMax[0],ry,rz];
      }else{
        l1a=[rx,rMin[1],rz];l1b=[rx,rMax[1],rz];
        l2a=[rx,ry,rMin[2]];l2b=[rx,ry,rMax[2]];
      }
    }else{
      const [vx,vy,vz]=state.vox,s=volMeta.shape,aff=volMeta.affine;
      if(name==='axial'){
        l1a=applyAffine(aff,[vx,-0.5,vz]);l1b=applyAffine(aff,[vx,s[1]-0.5,vz]);
        l2a=applyAffine(aff,[-0.5,vy,vz]);l2b=applyAffine(aff,[s[0]-0.5,vy,vz]);
      }else if(name==='coronal'){
        l1a=applyAffine(aff,[vx,vy,-0.5]);l1b=applyAffine(aff,[vx,vy,s[2]-0.5]);
        l2a=applyAffine(aff,[-0.5,vy,vz]);l2b=applyAffine(aff,[s[0]-0.5,vy,vz]);
      }else{
        l1a=applyAffine(aff,[vx,-0.5,vz]);l1b=applyAffine(aff,[vx,s[1]-0.5,vz]);
        l2a=applyAffine(aff,[vx,vy,-0.5]);l2b=applyAffine(aff,[vx,vy,s[2]-0.5]);
      }
    }
    const q1a=toPx(...proj2(l1a)),q1b=toPx(...proj2(l1b));
    const q2a=toPx(...proj2(l2a)),q2b=toPx(...proj2(l2b));
    ctx.save();
    ctx.strokeStyle='rgba(255,255,0,0.8)';
    ctx.lineWidth=Math.max(1,dpr);
    ctx.beginPath();
    ctx.moveTo(q1a[0],q1a[1]);ctx.lineTo(q1b[0],q1b[1]);
    ctx.moveTo(q2a[0],q2a[1]);ctx.lineTo(q2b[0],q2b[1]);
    ctx.stroke();
    ctx.restore();
  }
}

function drawAll2D(){
  for(const name of VIEW_ORDER)draw2DView(name);
}

function drawAll(){
  draw3D();
  drawAll2D();
  updateHudAndReadouts();
}

/* ---- Navigation and state synchronization ---- */
function setVoxelIndex(axis,val){
  if(!hasVolume)return;
  const next=clamp(Math.round(val),0,volMeta.shape[axis]-1);
  if(next===state.vox[axis]&&state.sliceMode==='native_voxel')return;
  state.vox[axis]=next;
  state.ras=applyAffine(volMeta.affine,state.vox);
  updateVolumeSlice(AXIS_TO_VIEW[axis]);
  syncSliceControls();
  drawAll();
}

function setRasCoordinate(axis,val){
  if(!hasVolume)return;
  const seg=worldAxisSegmentBounds(state.ras,axis);
  const lo=seg?seg[0]:volMeta.ras_bounds[0][axis];
  const hi=seg?seg[1]:volMeta.ras_bounds[1][axis];
  const next=clamp(val,lo,hi);
  state.ras[axis]=next;
  state.vox=rasToClampedVoxel(state.ras);
  updateVolumeSlice(AXIS_TO_VIEW[axis]);
  syncSliceControls();
  drawAll();
}

function stepSlice(axis,dir){
  if(!hasVolume||!state.showSlices)return;
  if(state.sliceMode==='world_ras'&&volMeta.is_oblique){
    setRasCoordinate(axis,state.ras[axis]+dir*volMeta.ras_steps[axis]);
  }else{
    setVoxelIndex(axis,state.vox[axis]+dir);
  }
}

function navigate2DAt(name,clientX,clientY){
  if(!hasVolume||!state.showSlices)return;
  const cEl=document.getElementById('slice-'+name);
  const st=sliceState[name];
  if(!st.proj)return;
  const rect=cEl.getBoundingClientRect();
  const px=(clientX-rect.left)*(cEl.width/Math.max(rect.width,1));
  const py=(clientY-rect.top)*(cEl.height/Math.max(rect.height,1));
  const {p0,a,b,c,d,width,height}=st.proj;
  const det=a*d-b*c;
  if(Math.abs(det)<1e-9)return;
  const rx=px-p0[0],ry=py-p0[1];
  const u=(d*rx-c*ry)/det;
  const v=(-b*rx+a*ry)/det;
  if(u<0||u>width||v<0||v>height)return;

  const spec=VIEW_SPECS[name];
  if(state.sliceMode==='world_ras'&&volMeta.is_oblique){
    const rMin=volMeta.ras_bounds[0],rMax=volMeta.ras_bounds[1];
    const nextRas=state.ras.slice();
    nextRas[spec.uAxis]=rMin[spec.uAxis]+(u/width)*(rMax[spec.uAxis]-rMin[spec.uAxis]);
    nextRas[spec.vAxis]=rMin[spec.vAxis]+(v/height)*(rMax[spec.vAxis]-rMin[spec.vAxis]);
    const vTest=applyAffine(volMeta.inv_affine,nextRas);
    const s=volMeta.shape;
    if(vTest[0]<-0.5||vTest[0]>s[0]-0.5||vTest[1]<-0.5||vTest[1]>s[1]-0.5||vTest[2]<-0.5||vTest[2]>s[2]-0.5)return;
    state.ras=nextRas;
    state.vox=rasToClampedVoxel(nextRas);
  }else{
    state.vox[spec.uAxis]=clamp(Math.floor(u),0,volMeta.shape[spec.uAxis]-1);
    state.vox[spec.vAxis]=clamp(Math.floor(v),0,volMeta.shape[spec.vAxis]-1);
    state.ras=applyAffine(volMeta.affine,state.vox);
  }
  for(const vName of VIEW_ORDER){
    if(vName!==name)updateVolumeSlice(vName);
  }
  syncSliceControls();
  drawAll();
}

function setSliceMode(mode){
  if(!hasVolume||!volMeta.is_oblique)return;
  if(mode!=='world_ras'&&mode!=='native_voxel')return;
  if(state.sliceMode===mode)return;
  state.sliceMode=mode;
  if(mode==='native_voxel'){
    state.vox=rasToClampedVoxel(state.ras);
    state.ras=applyAffine(volMeta.affine,state.vox);
  }else{
    state.ras=applyAffine(volMeta.affine,state.vox);
  }
  updateAllSlices();
  syncSliceControls();
  syncModeButtons();
  drawAll();
}

function setInterpolation(linear){
  state.linear=Boolean(linear);
  updateAllSlices();
  syncModeButtons();
  drawAll();
}

function setLayout(layout,shouldDraw=true){
  if(!hasAnatomy)layout='3d';
  if(layout!=='standard'&&layout!=='grid'&&layout!=='3d')return;
  state.layout=layout;
  document.getElementById('workspace').setAttribute('data-layout',layout);
  document.querySelectorAll('#layout-group .seg-btn').forEach(btn=>{
    const isAct=btn.dataset.layout===layout;
    btn.classList.toggle('active',isAct);
    btn.setAttribute('aria-pressed',String(isAct));
  });
  syncControlStates();
  if(shouldDraw)drawAll();
}

/* ---- UI binding & readouts ---- */
function setSidebarOpen(open,shouldDraw=true){
  const side=document.getElementById('side');
  const toggleBtn=document.getElementById('toggle-side');
  const restoreBtn=document.getElementById('restore-side');
  const resizer=document.getElementById('side-resizer');
  const backdrop=document.getElementById('side-backdrop');
  side.classList.toggle('collapsed',!open);
  toggleBtn.classList.toggle('active',open);
  toggleBtn.setAttribute('aria-pressed',String(open));
  toggleBtn.setAttribute('aria-expanded',String(open));
  if(restoreBtn)restoreBtn.hidden=open;
  if(resizer)resizer.hidden=!open;
  backdrop.hidden=!(open&&isNarrowViewport());
  if(shouldDraw)drawAll();
}

function setSidebarWidth(px){
  const side=document.getElementById('side');
  const maxW=Math.max(220,Math.min(520,Math.floor(window.innerWidth*0.55)));
  const w=clamp(Math.round(px),200,maxW);
  side.style.width=w+'px';
  side.style.flexBasis=w+'px';
  drawAll();
}

function setSideTopHeight(px){
  const side=document.getElementById('side');
  const topEl=document.getElementById('side-top');
  const hdr=side.querySelector('.tree-header');
  const sep=document.getElementById('anat-pill-sep');
  const avail=side.clientHeight-(hdr?hdr.offsetHeight:0)-(sep&&!sep.hidden?sep.offsetHeight:0);
  const maxH=Math.max(90,avail-110);
  const h=clamp(Math.round(px),76,maxH);
  topEl.style.maxHeight='none';
  topEl.style.flex=`0 0 ${h}px`;
  topEl.style.height=h+'px';
}

function resetSideTopHeight(){
  const topEl=document.getElementById('side-top');
  topEl.style.maxHeight='';
  topEl.style.flex='';
  topEl.style.height='';
}

function syncCameraPresetButtons(basis){
  let activeKey=null;
  for(const [k,p] of Object.entries(CAMERA_PRESETS)){
    if(dot(basis.zAxis,p.dir)>0.995){activeKey=k;break;}
  }
  document.querySelectorAll('.cam-btn').forEach(btn=>{
    const isAct=btn.dataset.cam===activeKey;
    btn.classList.toggle('active',isAct);
    btn.setAttribute('aria-pressed',String(isAct));
  });
}

function syncProjectionButton(){
  const btn=document.getElementById('btn-ortho');
  btn.classList.toggle('active',camera.parallel);
  btn.setAttribute('aria-pressed',String(camera.parallel));
}

function populateInfoList(containerId,rows){
  const el=document.getElementById(containerId);
  if(!el)return;
  el.textContent='';
  for(const [label,val,tip] of rows){
    const div=document.createElement('div');
    div.className='tree-info-row';
    const lbl=document.createTextNode(label+': ');
    const b=document.createElement('strong');
    b.textContent=val;
    div.appendChild(lbl);
    div.appendChild(b);
    div.title=tip||(label+': '+val);
    el.appendChild(div);
  }
}

function syncModeButtons(){
  const wr=document.getElementById('mode-world-ras');
  const nv=document.getElementById('mode-native');
  const sum=document.getElementById('align-summary');
  if(wr&&nv){
    const isWr=state.sliceMode==='world_ras';
    wr.classList.toggle('active',isWr);
    wr.setAttribute('aria-pressed',String(isWr));
    wr.textContent=(isWr?'\u25cf ':'\u25cb ')+'World RAS';
    nv.classList.toggle('active',!isWr);
    nv.setAttribute('aria-pressed',String(!isWr));
    nv.textContent=(!isWr?'\u25cf ':'\u25cb ')+'Native Voxel Grid';
    if(sum)sum.textContent='Slice alignment \u00b7 '+(isWr?'World RAS':'Native Voxel Grid');
  }
  const lin=document.getElementById('interp-linear');
  const near=document.getElementById('interp-nearest');
  if(lin&&near){
    lin.classList.toggle('active',state.linear);
    lin.setAttribute('aria-pressed',String(state.linear));
    near.classList.toggle('active',!state.linear);
    near.setAttribute('aria-pressed',String(!state.linear));
  }
}

function isAutoWl(){
  if(!state.wl||!state.autoWl)return true;
  return Math.abs(state.wl[0]-state.autoWl[0])<0.5&&Math.abs(state.wl[1]-state.autoWl[1])<0.5;
}

function syncWlControls(){
  if(!hasVolume||!state.wl||!volMeta.enc_range)return;
  const [eLo,eHi]=volMeta.enc_range,span=eHi-eLo;
  const wReal=(state.wl[0]/255)*span;
  const lReal=eLo+(state.wl[1]/255)*span;
  const wStr=formatNum(wReal),lStr=formatNum(lReal);
  document.getElementById('wl-readout').textContent=`W ${wStr} / L ${lStr}`;
  const slW=document.getElementById('wl-window');
  const slL=document.getElementById('wl-level');
  slW.value=String(clamp(Math.round(state.wl[0]),1,510));
  slW.setAttribute('aria-valuetext',wStr);
  document.getElementById('wl-window-val').textContent=wStr;
  slL.value=String(clamp(Math.round(state.wl[1]),0,255));
  slL.setAttribute('aria-valuetext',lStr);
  document.getElementById('wl-level-val').textContent=lStr;
  document.getElementById('btn-reset-wl').disabled=!state.showSlices||!state.autoWl||isAutoWl();
}

function syncControlStates(){
  const bundleDep=document.getElementById('bundle-dep');
  if(bundleDep){
    bundleDep.classList.toggle('dep-disabled',!state.showStreamlines);
    document.getElementById('opacity').disabled=!state.showStreamlines;
    const bcSel=document.getElementById('bundle-color');
    if(bcSel)bcSel.disabled=!state.showStreamlines;
  }
  const anatTreeDep=document.getElementById('anat-tree-dep');
  const anatDep=document.getElementById('anat-dep');
  if(anatDep){
    const off=!state.showSlices;
    if(anatTreeDep)anatTreeDep.classList.toggle('dep-disabled',off);
    anatDep.classList.toggle('dep-disabled',off);
    const ids=['slice-opacity','plane-axial','plane-coronal','plane-sagittal','slider-x','slider-y','slider-z','mode-world-ras','mode-native','interp-linear','interp-nearest','wl-window','wl-level'];
    for(const id of ids){
      const el=document.getElementById(id);
      if(el)el.disabled=off;
    }
    const chDisabled=off||!hasVolume||state.layout==='3d';
    document.getElementById('show-crosshairs').disabled=chDisabled;
    document.getElementById('crosshairs-row').classList.toggle('dep-disabled',chDisabled);
    const rstWl=document.getElementById('btn-reset-wl');
    if(rstWl)rstWl.disabled=off||!state.autoWl||isAutoWl();
    document.querySelectorAll('.pane-2d').forEach(p=>p.classList.toggle('slices-hidden',off));
  }
}

function syncSliceControls(){
  if(!hasVolume)return;
  const worldMode=state.sliceMode==='world_ras'&&volMeta.is_oblique;
  const ids=['x','y','z'];
  const lblNative=['Sagittal (X)','Coronal (Y)','Axial (Z)'];
  const lblWorld=['Sagittal (R)','Coronal (A)','Axial (S)'];
  for(let a=0;a<3;a++){
    const sl=document.getElementById('slider-'+ids[a]);
    const vl=document.getElementById('val-'+ids[a]);
    const lb=document.getElementById('lbl-'+ids[a]);
    if(lb)lb.textContent=worldMode?lblWorld[a]:lblNative[a];
    if(worldMode){
      const rMin=volMeta.ras_bounds[0][a],rMax=volMeta.ras_bounds[1][a];
      const steps=Math.max(1,Math.round((rMax-rMin)/Math.max(volMeta.ras_steps[a],1e-4)));
      sl.min='0';sl.max=String(steps);
      sl.value=String(clamp(Math.round((state.ras[a]-rMin)/(rMax-rMin+1e-9)*steps),0,steps));
      const mmTxt=state.ras[a].toFixed(1)+' mm';
      vl.textContent=mmTxt;
      sl.setAttribute('aria-valuetext',mmTxt);
    }else{
      sl.min='0';sl.max=String(volMeta.shape[a]-1);
      sl.value=String(state.vox[a]);
      vl.textContent=state.vox[a]+' / '+(volMeta.shape[a]-1);
      sl.setAttribute('aria-valuetext',`Slice ${state.vox[a]} of ${volMeta.shape[a]}`);
    }
  }
  const rasBox=document.getElementById('ras-readout');
  if(rasBox)rasBox.hidden=worldMode;
  document.getElementById('ras-r').textContent=state.ras[0].toFixed(1);
  document.getElementById('ras-a').textContent=state.ras[1].toFixed(1);
  document.getElementById('ras-s').textContent=state.ras[2].toFixed(1);
}

function updateHudAndReadouts(){
  const hud=document.getElementById('hud-status');
  const parts=[];
  if(hasVolume){
    const modeLbl=state.sliceMode==='world_ras'&&volMeta.is_oblique?'World RAS':'Native Grid';
    parts.push(`${modeLbl} · R ${state.ras[0].toFixed(1)} A ${state.ras[1].toFixed(1)} S ${state.ras[2].toFixed(1)} mm`);
    document.getElementById('tag-axial').textContent=state.sliceMode==='world_ras'&&volMeta.is_oblique?`Axial · S ${state.ras[2].toFixed(1)} mm`:`Axial · Z ${state.vox[2]}`;
    document.getElementById('tag-coronal').textContent=state.sliceMode==='world_ras'&&volMeta.is_oblique?`Coronal · A ${state.ras[1].toFixed(1)} mm`:`Coronal · Y ${state.vox[1]}`;
    document.getElementById('tag-sagittal').textContent=state.sliceMode==='world_ras'&&volMeta.is_oblique?`Sagittal · R ${state.ras[0].toFixed(1)} mm`:`Sagittal · X ${state.vox[0]}`;
  }
  parts.push(camera.parallel?'Ortho':'Persp');
  hud.textContent=parts.join(' · ');
  if(hasVolume&&state.wl&&volMeta.enc_range){
    syncWlControls();
  }
}

function setupUi(){
  const meta=sceneMeta;

  if((sceneData.streamlines||[]).length>0){
    document.getElementById('section-bundle').hidden=false;
    if(meta.bundle_name){
      const bn=document.getElementById('bundle-name');
      bn.textContent=meta.bundle_name;
      bn.title=meta.bundle_name;
    }
    const nShown=meta.num_streamlines||sceneData.streamlines.length;
    const nTotal=meta.total_streamlines||nShown;
    const bInfo=meta.bundle_info||{};
    const bRows=[];
    const srcCount=typeof bInfo.source_streamlines==='number'?bInfo.source_streamlines:nTotal;
    bRows.push(['Streamlines',srcCount.toLocaleString()]);
    bRows.push(['Visible streamlines',nTotal.toLocaleString()]);
    if(nShown!==nTotal){
      bRows.push(['Displayed (HTML)',nShown.toLocaleString()]);
    }
    if(typeof bInfo.vertices==='number'){
      bRows.push(['Vertices',bInfo.vertices.toLocaleString()]);
    }
    bRows.push(['Coordinates',bInfo.coordinates||'RAS (mm)']);
    populateInfoList('bundle-info-list',bRows);

    const sel=document.getElementById('bundle-color');
    sel.textContent='';
    const modeLabels={
      local_tangent:'Local Orientation (DEC)',
      orientation:'Orientation (Endpoints)',
      default:'Greyscale',
      scalar:(meta.scalar_legend&&meta.scalar_legend.title)?('Scalar \u00b7 '+meta.scalar_legend.title):'Scalar'
    };
    for(const mode of availableColorModes){
      const opt=document.createElement('option');
      opt.value=mode;
      opt.textContent=modeLabels[mode]||mode;
      sel.appendChild(opt);
    }
    sel.value=state.colorMode;

    const opPct=Math.round(state.bundleOpacity*100);
    const opEl=document.getElementById('opacity');
    opEl.value=String(opPct);
    opEl.setAttribute('aria-valuetext',opPct+'%');
    document.getElementById('opacity-val').textContent=opPct+'%';

    if(hasScalarLegend){
      const leg=meta.scalar_legend;
      document.getElementById('scalar-title').textContent=leg.title||'Scalar';
      document.getElementById('scalar-bar').style.background=`linear-gradient(to top,${leg.stops.join(',')})`;
      const tEl=document.getElementById('scalar-ticks');
      const vmin=Number(leg.vmin),vmax=Number(leg.vmax),vmid=0.5*(vmin+vmax);
      tEl.innerHTML=`<span>${formatNum(vmax)}</span><span>${formatNum(vmid)}</span><span>${formatNum(vmin)}</span>`;
      document.getElementById('scalar-legend').hidden=(state.colorMode!=='scalar');
    }
  }

  if(hasAnatomy){
    document.getElementById('section-anatomy').hidden=false;
    document.getElementById('anat-pill-sep').hidden=false;
    document.getElementById('anat-dep').hidden=false;
    document.getElementById('layout-group').hidden=false;
    document.getElementById('tb-layout-sep').hidden=false;
    document.getElementById('hint-2d').hidden=false;
    if(meta.anatomy_name){
      const an=document.getElementById('anat-name');
      an.textContent=meta.anatomy_name;
      an.title=meta.anatomy_name;
    }
    if(hasVolume){
      const shp=volMeta.shape;
      const src=volMeta.source_shape||shp;
      const downsampled=src[0]!==shp[0]||src[1]!==shp[1]||src[2]!==shp[2];
      const info=volMeta.info||{};
      const aRows=[['Dimensions',`${src[0]} \u00d7 ${src[1]} \u00d7 ${src[2]}`]];
      if(downsampled){
        aRows.push(['Exported grid',`${shp[0]} \u00d7 ${shp[1]} \u00d7 ${shp[2]}`]);
      }
      if(info.volume_desc){
        aRows.push(['Volumes',String(info.volume_desc)]);
      }
      if(Array.isArray(info.voxel_size)&&info.voxel_size.length===3){
        const u=info.spatial_unit||'mm';
        const vs=info.voxel_size.map(v=>Number(v).toFixed(2)).join(' \u00d7 ');
        aRows.push(['Voxel size',`${vs} ${u}`]);
      }
      const kind=volMeta.channels===3?'RGB':'scalar';
      aRows.push(['Data type',info.dtype?`${info.dtype} (${kind})`:kind]);
      if(info.axcodes){
        let oTxt=info.axcodes+' \u00b7 ';
        if(volMeta.is_oblique){
          const deg=Number(info.obliquity_deg||0);
          oTxt+=deg>=0.05?`Oblique (${deg.toFixed(1)}\u00b0)`:'Oblique';
        }else{
          oTxt+='Axis-aligned';
        }
        aRows.push(['Orientation',oTxt]);
      }
      if(Array.isArray(info.source_ras_bounds)&&info.source_ras_bounds.length===2){
        const lo=info.source_ras_bounds[0],hi=info.source_ras_bounds[1];
        const bTxt=`X [${lo[0].toFixed(1)}, ${hi[0].toFixed(1)}]; Y [${lo[1].toFixed(1)}, ${hi[1].toFixed(1)}]; Z [${lo[2].toFixed(1)}, ${hi[2].toFixed(1)}]`;
        aRows.push(['Bounds RAS (mm)',bTxt,'Bounds RAS (mm): '+bTxt]);
      }
      if(Array.isArray(info.intensity_range)&&info.intensity_range.length===2&&volMeta.channels!==3){
        aRows.push(['Intensity range',`${formatNum(info.intensity_range[0])} \u2013 ${formatNum(info.intensity_range[1])}`]);
      }
      populateInfoList('anat-info-list',aRows);

      const sop=Math.round(state.sliceOpacity*100);
      const sopEl=document.getElementById('slice-opacity');
      sopEl.value=String(sop);
      sopEl.setAttribute('aria-valuetext',sop+'%');
      document.getElementById('slice-opacity-val').textContent=sop+'%';
      document.getElementById('plane-axial').checked=state.showPlanes.axial;
      document.getElementById('plane-coronal').checked=state.showPlanes.coronal;
      document.getElementById('plane-sagittal').checked=state.showPlanes.sagittal;
      document.getElementById('show-crosshairs').checked=state.showCrosshairs;
      document.getElementById('anat-display-group').hidden=false;
      document.getElementById('oblique-controls').hidden=!volMeta.is_oblique;
      document.getElementById('interp-controls').hidden=false;
      document.getElementById('wl-controls').hidden=(volMeta.channels===3);
      syncSliceControls();
      syncModeButtons();
      syncWlControls();
    }else{
      document.getElementById('anat-info-node').hidden=true;
      document.getElementById('slice-sliders').hidden=true;
    }
  }
  setSidebarOpen(!isNarrowViewport(),false);
  setLayout(state.layout,false);
  syncProjectionButton();
  syncControlStates();
}

/* ---- Event listeners ---- */
let drag3D=null;
function endDrag3D(e){
  drag3D=null;
  if(e&&canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);
}
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('pointerdown',e=>{
  let mode='rotate';
  if(e.button===1||(e.button===0&&e.shiftKey))mode='pan';
  else if(e.button===2)mode='dolly';
  else if(e.button===0&&e.ctrlKey)mode='roll';
  drag3D={x:e.clientX,y:e.clientY,mode};
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointerup',endDrag3D);
canvas.addEventListener('pointercancel',endDrag3D);
canvas.addEventListener('pointermove',e=>{
  if(!drag3D)return;
  const dx=e.clientX-drag3D.x,dy=e.clientY-drag3D.y;
  if(drag3D.mode==='rotate'){
    rotateTrackball(dx,dy);
  }else if(drag3D.mode==='pan'){
    panCamera(dx,dy);
  }else if(drag3D.mode==='dolly'){
    const h=Math.max(canvas.clientHeight,1);
    dollyCamera(Math.pow(1.1,10*(-dy/h)));
  }else if(drag3D.mode==='roll'){
    const rect=canvas.getBoundingClientRect();
    const cx=rect.left+rect.width*0.5,cy=rect.top+rect.height*0.5;
    const a0=Math.atan2(drag3D.y-cy,drag3D.x-cx);
    const a1=Math.atan2(e.clientY-cy,e.clientX-cx);
    rollCamera(-(a1-a0));
  }
  drag3D.x=e.clientX;drag3D.y=e.clientY;
  draw3D();
});
canvas.addEventListener('wheel',e=>{
  e.preventDefault();
  const sign=e.deltaY<0?1:-1;
  const mag=Math.min(Math.abs(e.deltaY)/100,2.5);
  dollyCamera(Math.pow(1.1,2.0*sign*Math.max(mag,0.5)));
  draw3D();
},{passive:false});

cubeCanvas.addEventListener('pointermove',e=>{
  const hit=hitTestCubeFace(e.clientX,e.clientY);
  cubeCanvas.style.cursor=hit?'pointer':'default';
  if(hit!==hoveredCubeFace){hoveredCubeFace=hit;drawOrientationCube(getCameraBasis());}
});
cubeCanvas.addEventListener('pointerleave',()=>{
  cubeCanvas.style.cursor='default';
  if(hoveredCubeFace!==null){hoveredCubeFace=null;drawOrientationCube(getCameraBasis());}
});
cubeCanvas.addEventListener('click',e=>{
  const hit=hitTestCubeFace(e.clientX,e.clientY);
  if(hit&&CAMERA_PRESETS[hit]){
    setCameraDirection(CAMERA_PRESETS[hit].dir,CAMERA_PRESETS[hit].up);
  }
});

let wlRafId=0;
function scheduleWlRedraw(){
  if(wlRafId)return;
  wlRafId=requestAnimationFrame(()=>{
    wlRafId=0;
    updateAllSlices();
    drawAll();
  });
}
function flushWlRedraw(){
  if(wlRafId){
    cancelAnimationFrame(wlRafId);
    wlRafId=0;
    updateAllSlices();
    drawAll();
  }
}

for(const name of VIEW_ORDER){
  const cEl=document.getElementById('slice-'+name);
  let drag2D=null;
  const endDrag2D=(e)=>{
    if(drag2D&&drag2D.mode==='wl')flushWlRedraw();
    drag2D=null;
    if(e&&cEl.hasPointerCapture(e.pointerId))cEl.releasePointerCapture(e.pointerId);
  };
  cEl.addEventListener('contextmenu',e=>e.preventDefault());
  cEl.addEventListener('pointerdown',e=>{
    if(!hasVolume||!state.showSlices)return;
    if(e.button===0&&e.shiftKey&&state.wl){
      drag2D={mode:'wl',x0:e.clientX,y0:e.clientY,w0:state.wl[0],l0:state.wl[1]};
      cEl.setPointerCapture(e.pointerId);
    }else if(e.button===0){
      drag2D={mode:'nav'};
      cEl.setPointerCapture(e.pointerId);
      navigate2DAt(name,e.clientX,e.clientY);
    }
  });
  cEl.addEventListener('pointermove',e=>{
    if(!drag2D)return;
    if(drag2D.mode==='wl'){
      const rect=cEl.getBoundingClientRect();
      const gain=Math.exp(clamp(3*(e.clientX-drag2D.x0)/Math.max(rect.width,1),-8,8));
      const nextW=clamp(drag2D.w0*gain,1,1020);
      const nextL=clamp(drag2D.l0-drag2D.w0*(e.clientY-drag2D.y0)/Math.max(rect.height,1),-255,510);
      state.wl=[nextW,nextL];
      syncWlControls();
      scheduleWlRedraw();
    }else if(drag2D.mode==='nav'){
      navigate2DAt(name,e.clientX,e.clientY);
    }
  });
  cEl.addEventListener('pointerup',endDrag2D);
  cEl.addEventListener('pointercancel',endDrag2D);
  cEl.addEventListener('wheel',e=>{
    if(!hasVolume||!state.showSlices)return;
    e.preventDefault();
    stepSlice(VIEW_SPECS[name].axis,e.deltaY<0?1:-1);
  },{passive:false});
}

document.getElementById('toggle-side').addEventListener('click',()=>{
  const isOpen=document.getElementById('side').classList.contains('collapsed');
  setSidebarOpen(isOpen,true);
});
document.getElementById('close-side').addEventListener('click',()=>{
  setSidebarOpen(false,true);
  document.getElementById('restore-side').focus();
});
document.getElementById('restore-side').addEventListener('click',()=>{
  setSidebarOpen(true,true);
  document.getElementById('close-side').focus();
});
document.getElementById('side-backdrop').addEventListener('click',()=>{
  setSidebarOpen(false,true);
  document.getElementById('toggle-side').focus();
});

const sideResizer=document.getElementById('side-resizer');
let dragSideW=null;
const endSideW=(e)=>{
  dragSideW=null;
  sideResizer.classList.remove('dragging');
  if(e&&sideResizer.hasPointerCapture(e.pointerId))sideResizer.releasePointerCapture(e.pointerId);
};
sideResizer.addEventListener('pointerdown',e=>{
  if(e.button!==0)return;
  e.preventDefault();
  dragSideW={x0:e.clientX,w0:document.getElementById('side').getBoundingClientRect().width};
  sideResizer.classList.add('dragging');
  sideResizer.setPointerCapture(e.pointerId);
});
sideResizer.addEventListener('pointermove',e=>{
  if(!dragSideW)return;
  setSidebarWidth(dragSideW.w0+(e.clientX-dragSideW.x0));
});
sideResizer.addEventListener('pointerup',endSideW);
sideResizer.addEventListener('pointercancel',endSideW);
sideResizer.addEventListener('dblclick',()=>setSidebarWidth(268));
sideResizer.addEventListener('keydown',e=>{
  const w=document.getElementById('side').getBoundingClientRect().width;
  if(e.key==='ArrowRight'){e.preventDefault();e.stopPropagation();setSidebarWidth(w+16);}
  else if(e.key==='ArrowLeft'){e.preventDefault();e.stopPropagation();setSidebarWidth(w-16);}
  else if(e.key==='Home'){e.preventDefault();e.stopPropagation();setSidebarWidth(268);}
});

const pillSep=document.getElementById('anat-pill-sep');
let dragSplitY=null;
const endSplitY=(e)=>{
  dragSplitY=null;
  pillSep.classList.remove('dragging');
  if(e&&pillSep.hasPointerCapture(e.pointerId))pillSep.releasePointerCapture(e.pointerId);
};
pillSep.addEventListener('pointerdown',e=>{
  if(e.button!==0)return;
  e.preventDefault();
  dragSplitY={y0:e.clientY,h0:document.getElementById('side-top').getBoundingClientRect().height};
  pillSep.classList.add('dragging');
  pillSep.setPointerCapture(e.pointerId);
});
pillSep.addEventListener('pointermove',e=>{
  if(!dragSplitY)return;
  setSideTopHeight(dragSplitY.h0+(e.clientY-dragSplitY.y0));
});
pillSep.addEventListener('pointerup',endSplitY);
pillSep.addEventListener('pointercancel',endSplitY);
pillSep.addEventListener('dblclick',resetSideTopHeight);
pillSep.addEventListener('keydown',e=>{
  const h=document.getElementById('side-top').getBoundingClientRect().height;
  if(e.key==='ArrowDown'){e.preventDefault();e.stopPropagation();setSideTopHeight(h+20);}
  else if(e.key==='ArrowUp'){e.preventDefault();e.stopPropagation();setSideTopHeight(h-20);}
  else if(e.key==='Home'){e.preventDefault();e.stopPropagation();resetSideTopHeight();}
});
document.querySelectorAll('#layout-group .seg-btn').forEach(btn=>{
  btn.addEventListener('click',()=>setLayout(btn.dataset.layout));
});
document.querySelectorAll('.cam-btn').forEach(btn=>{
  btn.addEventListener('click',()=>{
    const p=CAMERA_PRESETS[btn.dataset.cam];
    if(p)setCameraDirection(p.dir,p.up);
  });
});
document.getElementById('btn-ortho').addEventListener('click',()=>setParallelProjection(!camera.parallel));
document.getElementById('btn-reset-cam').addEventListener('click',resetCamera);

document.getElementById('streamlines').addEventListener('input',e=>{
  state.showStreamlines=e.target.checked;
  syncControlStates();
  draw3D();
});
document.getElementById('bundle-color').addEventListener('change',e=>{
  setColorMode(e.target.value);
});
document.getElementById('opacity').addEventListener('input',e=>{
  state.bundleOpacity=clamp(Number(e.target.value)/100,0,1);
  const pct=Math.round(state.bundleOpacity*100)+'%';
  document.getElementById('opacity-val').textContent=pct;
  e.target.setAttribute('aria-valuetext',pct);
  draw3D();
});
document.getElementById('slices').addEventListener('input',e=>{
  state.showSlices=e.target.checked;
  syncControlStates();
  drawAll();
});
document.getElementById('slice-opacity').addEventListener('input',e=>{
  state.sliceOpacity=clamp(Number(e.target.value)/100,0,1);
  const pct=Math.round(state.sliceOpacity*100)+'%';
  document.getElementById('slice-opacity-val').textContent=pct;
  e.target.setAttribute('aria-valuetext',pct);
  draw3D();
});
for(const name of VIEW_ORDER){
  document.getElementById('plane-'+name).addEventListener('input',e=>{
    state.showPlanes[name]=e.target.checked;
    draw3D();
  });
}
document.getElementById('show-crosshairs').addEventListener('input',e=>{
  state.showCrosshairs=e.target.checked;
  drawAll2D();
});
['x','y','z'].forEach((ax,idx)=>{
  document.getElementById('slider-'+ax).addEventListener('input',e=>{
    if(!hasVolume||!state.showSlices)return;
    const raw=Number(e.target.value);
    if(state.sliceMode==='world_ras'&&volMeta.is_oblique){
      const rMin=volMeta.ras_bounds[0][idx],rMax=volMeta.ras_bounds[1][idx];
      const maxSteps=Math.max(1,Number(e.target.max));
      setRasCoordinate(idx,rMin+(raw/maxSteps)*(rMax-rMin));
    }else{
      setVoxelIndex(idx,raw);
    }
  });
});
document.getElementById('mode-world-ras').addEventListener('click',()=>setSliceMode('world_ras'));
document.getElementById('mode-native').addEventListener('click',()=>setSliceMode('native_voxel'));
document.getElementById('interp-linear').addEventListener('click',()=>setInterpolation(true));
document.getElementById('interp-nearest').addEventListener('click',()=>setInterpolation(false));
document.getElementById('wl-window').addEventListener('input',e=>{
  if(!hasVolume||!state.wl||!state.showSlices)return;
  state.wl=[clamp(Number(e.target.value),1,510),state.wl[1]];
  syncWlControls();
  scheduleWlRedraw();
});
document.getElementById('wl-level').addEventListener('input',e=>{
  if(!hasVolume||!state.wl||!state.showSlices)return;
  state.wl=[state.wl[0],clamp(Number(e.target.value),0,255)];
  syncWlControls();
  scheduleWlRedraw();
});
document.getElementById('btn-reset-wl').addEventListener('click',()=>{
  if(!state.autoWl||!state.showSlices)return;
  flushWlRedraw();
  state.wl=state.autoWl.slice();
  updateAllSlices();
  drawAll();
});

window.addEventListener('keydown',e=>{
  const sideEl=document.getElementById('side');
  if(e.key==='Escape'&&isNarrowViewport()&&!sideEl.classList.contains('collapsed')){
    e.preventDefault();
    setSidebarOpen(false,true);
    document.getElementById('toggle-side').focus();
    return;
  }
  if(e.altKey||e.metaKey)return;
  const tgt=e.target;
  const tag=tgt&&tgt.tagName?tgt.tagName:'';
  if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT'||tag==='BUTTON'||tag==='SUMMARY')return;
  if(tgt&&tgt.getAttribute&&tgt.getAttribute('role')==='separator')return;
  if(tgt&&tgt.closest&&tgt.closest('#side'))return;
  if(e.key==='r'||e.key==='R'){e.preventDefault();resetCamera();return;}
  if(e.key==='o'||e.key==='O'){e.preventDefault();setParallelProjection(!camera.parallel);return;}
  if(e.key==='['){e.preventDefault();setSidebarOpen(sideEl.classList.contains('collapsed'),true);return;}
  if(hasAnatomy&&!e.ctrlKey&&!e.shiftKey){
    if(e.key==='1'){e.preventDefault();setLayout('standard');return;}
    if(e.key==='2'){e.preventDefault();setLayout('grid');return;}
    if(e.key==='3'){e.preventDefault();setLayout('3d');return;}
  }
  if(e.key==='+'||e.key==='='){e.preventDefault();dollyCamera(1.15);draw3D();return;}
  if(e.key==='-'||e.key==='_'){e.preventDefault();dollyCamera(1/1.15);draw3D();return;}
  const orbitMode=(e.shiftKey||!hasVolume||!state.showSlices);
  if(e.key==='ArrowUp'){
    e.preventDefault();
    if(orbitMode){rotateTrackball(0,-18);draw3D();}else stepSlice(e.ctrlKey?1:2,1);
  }else if(e.key==='ArrowDown'){
    e.preventDefault();
    if(orbitMode){rotateTrackball(0,18);draw3D();}else stepSlice(e.ctrlKey?1:2,-1);
  }else if(e.key==='ArrowRight'){
    e.preventDefault();
    if(orbitMode){rotateTrackball(18,0);draw3D();}else stepSlice(0,1);
  }else if(e.key==='ArrowLeft'){
    e.preventDefault();
    if(orbitMode){rotateTrackball(-18,0);draw3D();}else stepSlice(0,-1);
  }
});
narrowMq.addEventListener('change',e=>{
  if(e.matches){
    setSidebarOpen(false,true);
  }else{
    document.getElementById('side-backdrop').hidden=true;
    drawAll();
  }
});
window.addEventListener('resize',()=>{
  const sideOpen=!document.getElementById('side').classList.contains('collapsed');
  document.getElementById('side-backdrop').hidden=!(sideOpen&&isNarrowViewport());
  drawAll();
});

/* ---- Diagnostic hook for automated verification ---- */
window.__tracteditViewer={
  getState:()=>({
    ready:state.ready,
    draws:state.draws,
    layout:state.layout,
    sliceMode:state.sliceMode,
    linear:state.linear,
    vox:state.vox.slice(),
    ras:state.ras.slice(),
    wl:state.wl?state.wl.slice():null,
    hasVolume,
    isOblique:hasVolume?Boolean(volMeta.is_oblique):false,
    volumeShape:hasVolume?volMeta.shape.slice():null,
    showStreamlines:state.showStreamlines,
    colorMode:state.colorMode,
    availableColorModes:availableColorModes.slice(),
    showSlices:state.showSlices,
    sliceCorners:Object.fromEntries(VIEW_ORDER.map(n=>[n,sliceState[n].corners])),
    camera:{
      position:camera.position.slice(),
      focalPoint:camera.focalPoint.slice(),
      viewUp:camera.viewUp.slice(),
      viewAngle:camera.viewAngle,
      parallel:camera.parallel,
      parallelScale:camera.parallelScale
    }
  }),
  sampleSliceAlpha:(name,uNorm,vNorm)=>{
    const st=sliceState[name];
    if(!st||!st.ready)return null;
    const x=clamp(Math.floor(uNorm*st.width),0,st.width-1);
    const y=clamp(Math.floor(vNorm*st.height),0,st.height-1);
    const px=st.offscreen.getContext('2d').getImageData(x,y,1,1).data;
    return px[3];
  }
};

/* ---- Startup ---- */
async function init(){
  const wsEl=document.getElementById('workspace');
  const loadEl=document.getElementById('loading-status');
  buildStreamlineVbo();
  includeVolumeBounds();
  initCameraFromBounds();
  setupUi();
  if(hasVolume||hasLegacySlices){
    wsEl.setAttribute('aria-busy','true');
    loadEl.textContent=hasVolume?'Loading anatomical volume\u2026':'Loading anatomical slices\u2026';
    loadEl.hidden=false;
  }
  if(hasVolume){
    volBytes=await decodeGzipBase64(volMeta.data_gzip_b64);
    updateAllSlices();
  }else if(hasLegacySlices){
    await loadLegacySlices();
  }
  loadEl.hidden=true;
  wsEl.removeAttribute('aria-busy');
  state.ready=true;
  drawAll();
}
init().catch(err=>{
  const wsEl=document.getElementById('workspace');
  const loadEl=document.getElementById('loading-status');
  if(loadEl)loadEl.hidden=true;
  if(wsEl)wsEl.removeAttribute('aria-busy');
  errorEl.textContent='Failed to initialize viewer: '+(err&&err.message?err.message:String(err))+'. Reload the file in a modern WebGL-capable browser.';
  console.error(err);
});
</script>
</body>
</html>"""
