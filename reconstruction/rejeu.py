"""Fabrique une page autonome qui REJOUE la reconstruction d'un scan en 3D (aucun serveur nécessaire).

    python reconstruction/rejeu.py scans/<dossier> [--nom scan]      ->  scans/<dossier>/rejeu.html

La page montre le modèle qui apparaît dans l'ordre où il a été scanné, le trajet de la caméra, sa position et son
champ de vision, et une frise du temps colorée : vert = image suivie, orange = position retrouvée par les repères,
rouge = image non placée (suivi perdu, image trop pauvre, ou position refusée par l'accéléromètre).
Z Q S D : se déplacer, Espace / Maj : monter / descendre, clic gauche : tourner, bouton du milieu : déplacer, molette : zoomer.
Clic sur un point : son instant. Alt + glisser : entourer une zone, la page liste les moments du scan qui l'ont fabriquée.
P ou Entrée : lecture/pause ; flèches gauche/droite : reculer/avancer d'une demi-seconde.
"""
import base64, glob, json, os, struct, sys
import numpy as np
from PIL import Image


def arg(nom, defaut):
    return sys.argv[sys.argv.index(nom) + 1] if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/\\"); nom = arg("--nom", "scan")
    b = open(os.path.join(d, nom + ".bin"), "rb").read(); k = struct.unpack("<I", b[:4])[0]
    q = np.frombuffer(b, "<i2", k * 3, 8).reshape(k, 3); rvb = np.frombuffer(b, np.uint8, k * 3, 8 + k * 6).reshape(k, 3)
    suf = "" if nom == "scan" else "-" + nom
    poses = json.load(open(os.path.join(d, "trajectoire" + suf + ".json")))
    etats = json.load(open(os.path.join(d, "etats" + suf + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + suf + ".json"), encoding="utf-8"))
    # De quelle image vient chaque position ? Le calcul l'écrit dans images*.json. Pour un calcul plus ancien, on le
    # retrouve : même tri et même pas que le calcul, et le second dossier donné par --suite s'il y a eu un complément.
    racine = os.path.dirname(os.path.abspath(d))
    f_img = os.path.join(d, "images" + suf + ".json")
    if os.path.exists(f_img):
        origine = json.load(open(f_img))
    else:
        def numeros(dos):
            return sorted(int(os.path.basename(x)[:6]) for x in glob.glob(os.path.join(dos, "depth", "*.png")))
        n1 = prog.get("debut_du_complement") or len(poses)
        tous = numeros(d)
        pas = next((p for p in (1, 2, 3, 4) if len(tous[::p]) == n1), None) or max(1, round(len(tous) / max(n1, 1)))
        origine = [[os.path.basename(d), k] for k in tous[::pas][:n1]]
        if "--suite" in sys.argv:
            d2 = arg("--suite", "").rstrip("/\\")
            origine += [[os.path.basename(d2), k] for k in numeros(d2)[::pas]]
        print("correspondance retrouvée : une image sur", pas, "|", len(origine), "images pour", len(poses), "positions")
        json.dump(origine, open(f_img, "w"))          # gardée : l'éditeur (refondre.py) en a besoin
    n = min(len(poses), len(origine))
    profs = [os.path.join(racine, o[0], "depth", "%06d.png" % o[1]) for o in origine[:n]]
    # heure de chaque position, en secondes depuis le début du premier scan (30 images par seconde ; les scans s'enchaînent)
    scans_vus, depart, heures, quel = [], {}, [], []
    for o in origine[:n]:
        if o[0] not in depart:
            depart[o[0]] = (heures[-1] + 1.0) if heures else 0.0; scans_vus.append(o[0])
        heures.append(round(depart[o[0]] + o[1] / 30.0, 3)); quel.append(scans_vus.index(o[0]))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    xyz = q / 1000.0 * np.array([1, -1, 1])    # retour au repère du calcul (y vers le bas)
    # à quelle image chaque point apparaît-il ? la première image placée qui le voit à la bonne distance
    premiere = np.full(k, n, dtype=np.int32)
    for i in range(0, n, 6):
        if etats[i] == 0 or poses[i] is None:
            continue
        reste = np.nonzero(premiere == n)[0]
        if len(reste) == 0:
            break
        M = np.linalg.inv(np.array(poses[i])); c = xyz[reste] @ M[:3, :3].T + M[:3, 3]
        z = c[:, 2]; ok = z > 0.3
        u = np.zeros(len(z), int); v = np.zeros(len(z), int)
        u[ok] = np.round(c[ok, 0] * fx / z[ok] + cx).astype(int); v[ok] = np.round(c[ok, 1] * fy / z[ok] + cy).astype(int)
        ok &= (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
        p = np.asarray(Image.open(profs[i]), dtype=np.float32) / 1000.0
        vu = np.zeros(len(z), bool); vu[ok] = np.abs(p[v[ok], u[ok]] - z[ok]) < 0.10
        premiere[reste[vu]] = i
    ordre = np.argsort(premiere, kind="stable")
    q2, rvb2, prem = q[ordre], rvb[ordre], premiere[ordre]
    compte = np.searchsorted(prem, np.arange(n + 1), side="right")          # nombre de points visibles à l'image i
    cam = [None if (poses[i] is None) else [round(float(x), 4) for x in np.array(poses[i])[:3, :].ravel()] for i in range(n)]
    evts = {"retrouvees": [x[0] for x in prog.get("positions_retrouvees", [])],
            "glissements": [x[0] for x in prog.get("derives_vues", []) if len(x) == 5],
            "pertes": prog.get("pertes_puis_reprises", [])}
    donnees = {"n": n, "k": int(k), "etats": etats[:n], "cam": cam, "compte": compte.tolist(), "evts": evts, "titre": os.path.basename(d) + suf, "heures": heures, "quel": quel, "scans": scans_vus, "dossier": os.path.basename(d), "appliquees": int(prog.get("corrections", 0) or 0), "etiquette": (open(os.path.join(d, "nom.txt"), encoding="utf-8").read().strip() if os.path.exists(os.path.join(d, "nom.txt")) else ""), "base": nom[:-6] if nom.endswith("-edite") else nom, "edite": nom.endswith("-edite"),
               "pts": base64.b64encode(q2.astype("<i2").tobytes()).decode(), "rvb": base64.b64encode(rvb2.tobytes()).decode()}
    # pas de la grille des points (taille des cubes du mode « voxels ») : distance médiane d'un point à son plus proche voisin
    try:
        from scipy.spatial import cKDTree
        tous_pts = q2 / 1000.0
        ech = tous_pts[:: max(1, len(q2) // 20000)]
        donnees["pas"] = round(float(np.median(cKDTree(tous_pts).query(ech, k=2)[0][:, 1])), 4)
    except Exception:
        donnees["pas"] = 0.02
    # surfaces en triangles (maillage.py), pour les modes « lignes » et « solide », si elles ont été calculées
    for cle, fich in (("maillage", nom + "-maillage.bin"), ("lisse", nom + "-maillage-lisse.bin")):
        f = os.path.join(d, fich)
        if os.path.exists(f):
            donnees[cle] = base64.b64encode(open(f, "rb").read()).decode()
    html = PAGE.replace("/*DONNEES*/", "const D=" + json.dumps(donnees, ensure_ascii=False) + ";")
    sortie = os.path.join(d, "rejeu" + suf + ".html")
    open(sortie, "w", encoding="utf-8").write(html)
    if "--fini" in sys.argv:                          # appelé à la fin d'une refonte : on le dit à l'éditeur
        ff = os.path.join(d, arg("--fini", ""))
        etat = json.load(open(ff, encoding="utf-8")) if os.path.exists(ff) else {}
        etat["etat"] = "terminé"
        open(ff, "w", encoding="utf-8").write(json.dumps(etat, ensure_ascii=False))
    print(sortie, round(os.path.getsize(sortie) / 1e6, 1), "Mo ; points jamais attribués à une image :", int((premiere == n).sum()))


PAGE = r"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Rejeu du scan</title>
<style>html,body{margin:0;height:100%;background:#0b1016;color:#cfd8e3;font:14px system-ui,sans-serif;overflow:hidden}
canvas#c{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
#bas{position:absolute;left:0;right:0;bottom:0;padding:10px 14px;background:#0b1016e6;border-top:1px solid #223}
#frise{width:100%;height:26px;display:block;cursor:pointer;border-radius:4px}
#info{position:absolute;left:12px;top:10px;background:#0b1016cc;padding:10px 12px;border-radius:8px;line-height:1.6;max-width:330px}
button,select{background:#18222e;color:#cfd8e3;border:1px solid #2b3a4d;border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
#cadre{display:none;position:absolute;border:1.5px dashed #ff5cf0;background:#ff5cf022;pointer-events:none}
#selinfo{position:absolute;right:12px;top:10px;background:#0b1016d9;padding:10px 12px;border-radius:8px;line-height:1.55;width:370px;max-height:55%;overflow:auto;font-size:13px}
#selinfo a{color:#ff9bf5;cursor:pointer;text-decoration:underline}
#selinfo button{margin:6px 6px 0 0}
.rep{position:absolute;transform:translate(-50%,-50%);width:22px;height:22px;border-radius:50%;font:700 12px system-ui;line-height:22px;text-align:center;color:#000;pointer-events:none;border:2px solid #000}
#corr{position:absolute;left:12px;top:128px;background:#0b1016cc;padding:8px 12px;border-radius:8px;line-height:1.5;max-width:330px;font-size:13px}
.l{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px}</style></head><body>
<canvas id="c"></canvas>
<div id="info"><b id="titre"></b><br><span id="etat"></span><br><span id="evt" style="color:#ffb454"></span></div>
<div id="cadre"></div><div id="reperes"></div><div id="corr"></div><div id="ret" style="position:absolute;right:12px;bottom:92px;background:#0b1016cc;padding:8px 12px;border-radius:8px;font-size:13px;line-height:1.6"></div><div id="selinfo"><b>Sélection</b><br><span style="color:#8b98a8">Clic sur un point : quand a-t-il été scanné ?<br>Alt + glisser : entourer une zone pour voir quels moments du scan l’ont fabriquée.<br>Alt + Maj + glisser : ajouter à la sélection. Alt + Ctrl + glisser : en retirer.</span></div>
<div id="bas"><canvas id="frise"></canvas>
<div style="margin-top:8px;display:flex;gap:10px;align-items:center;flex-wrap:wrap"><button id="jouer">Lecture</button>
<select id="vit"><option value="1">vitesse réelle</option><option value="3" selected>3 fois plus vite</option><option value="10">10 fois plus vite</option></select>
<button id="fin">Aller à la fin</button><button id="bsel">Sélectionner une zone</button><button id="bdesel">Désélectionner</button><label><input type="checkbox" id="suivre"> regarder par la caméra</label>
<select id="mode" title="Affichage"><option value="reel">Couleurs réelles</option><option value="dist">Distance au capteur</option><option value="temps">Moment de prise de vue</option><option value="lignes">Lignes (triangles)</option><option value="solide">Solide</option><option value="lisse">Solide lissé</option></select>
<label title="Superpose les arêtes des triangles à l'affichage choisi"><input type="checkbox" id="avecLignes"> + lignes</label>
<select id="taille" title="Type de points"><option value="0.6">points fins</option><option value="1" selected>points normaux</option><option value="2">gros points</option><option value="3.5">très gros points</option><option value="cubes">cubes (voxels)</option><option value="cubes2">gros cubes</option></select>
<span><span class="l" style="background:#3fb950"></span>suivie<span class="l" style="background:#ffb454"></span>retrouvée par les repères<span class="l" style="background:#f85149"></span>non placée<span class="l" style="background:#58a6ff"></span>glissement corrigé</span></div></div>
<script>
/*DONNEES*/
const c=document.getElementById('c'),gl=c.getContext('webgl',{antialias:true});
function b64(s,T){const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return new T(u.buffer)}
const q=b64(D.pts,Int16Array),pos=new Float32Array(q.length);for(let i=0;i<q.length;i++)pos[i]=q[i]/1000;
const col=b64(D.rvb,Uint8Array);
function prog(vs,fs){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);gl.attachShader(p,h)}gl.linkProgram(p);return p}
const P=prog('attribute vec3 p;attribute vec3 k;uniform mat4 m;uniform float t;varying vec3 v;void main(){gl_Position=m*vec4(p,1.);gl_PointSize=t;v=k;}','precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,1.);}');
const L=prog('attribute vec3 p;uniform mat4 m;void main(){gl_Position=m*vec4(p,1.);}','precision mediump float;uniform vec3 k;void main(){gl_FragColor=vec4(k,1.);}');
const bp=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bp);gl.bufferData(gl.ARRAY_BUFFER,pos,gl.STATIC_DRAW);
const bc=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bc);gl.bufferData(gl.ARRAY_BUFFER,col,gl.STATIC_DRAW);
// trajet : position de la caméra à chaque image (repère de la page : y vers le haut)
// le trajet ne passe que par les images PLACÉES : une image écartée garde la position de la dernière placée
const traj=new Float32Array(D.n*3);let dern=null;for(let i=0;i<D.n;i++){const m=D.cam[i];if(m&&D.etats[i]>0)dern=[m[3],-m[7],m[11]];if(dern)traj.set(dern,i*3)}
{let prem=null;for(let i=0;i<D.n&&!prem;i++){const m=D.cam[i];if(m&&D.etats[i]>0)prem=[m[3],-m[7],m[11]]}if(prem)for(let i=0;i<D.n;i++){if(D.cam[i]&&D.etats[i]>0)break;traj.set(prem,i*3)}}
const bt=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bt);gl.bufferData(gl.ARRAY_BUFFER,traj,gl.STATIC_DRAW);
const bf=gl.createBuffer();
let Mvue=null;let img=0,joue=false,az=0.6,el=0.5,dist=7,cible=[0,0,2];
{let s=[0,0,0],nb=0;for(let i=0;i<pos.length;i+=300){s[0]+=pos[i];s[1]+=pos[i+1];s[2]+=pos[i+2];nb++}cible=s.map(x=>x/nb)}
function mul(a,b){const r=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];r[i*4+j]=s}return r}
function persp(f,a,n,z){const t=1/Math.tan(f/2);return new Float32Array([-t/a,0,0,0,0,t,0,0,0,0,(z+n)/(n-z),-1,0,0,2*z*n/(n-z),0])}
function regard(e,c,u){const f=norm(sub(c,e)),s=norm(croix(f,u)),v=croix(s,f);return new Float32Array([s[0],v[0],-f[0],0,s[1],v[1],-f[1],0,s[2],v[2],-f[2],0,-dot(s,e),-dot(v,e),dot(f,e),1])}
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],croix=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>{const l=Math.hypot(...a)||1;return a.map(x=>x/l)};
function coin(m,x,y,z){return [m[0]*x+m[1]*y+m[2]*z+m[3],-(m[4]*x+m[5]*y+m[6]*z+m[7]),m[8]*x+m[9]*y+m[10]*z+m[11]]}
function camValide(i){for(let j=i;j>=0;j--)if(D.cam[j]&&D.etats[j]>0)return D.cam[j];return null}
function dessine(){clavier();const w=c.clientWidth*devicePixelRatio,h=c.clientHeight*devicePixelRatio;if(c.width!=w||c.height!=h){c.width=w;c.height=h}
 gl.viewport(0,0,w,h);gl.clearColor(.043,.063,.086,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
 const i=Math.floor(img),mc=camValide(i);let vue;
 if(document.getElementById('suivre').checked&&mc){const e=coin(mc,0,0,0);vue=regard(e,coin(mc,0,0,1),sub(coin(mc,0,-1,0),e))}
 else{const e=[cible[0]+dist*Math.cos(el)*Math.sin(az),cible[1]+dist*Math.sin(el),cible[2]-dist*Math.cos(el)*Math.cos(az)];vue=regard(e,cible,[0,1,0])}
 const m=mul(persp(1.0,w/h,0.05,60),vue);Mvue=m;
 const mm=(modeAff=='lignes'||modeAff=='solide'||modeAff=='lisse')?maillageDe(modeAff):null;let a,k;
 if(mm)dessineMaillage(mm,m);else if(cubes&&extI)dessineCubes(m,D.compte[Math.min(i,D.n)]);else{
 gl.useProgram(P);gl.uniformMatrix4fv(gl.getUniformLocation(P,'m'),false,m);gl.uniform1f(gl.getUniformLocation(P,'t'),taillePts*Math.max(1.5,2.2*devicePixelRatio));
 a=gl.getAttribLocation(P,'p');gl.bindBuffer(gl.ARRAY_BUFFER,bp);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0);
 k=gl.getAttribLocation(P,'k');gl.bindBuffer(gl.ARRAY_BUFFER,bc);gl.enableVertexAttribArray(k);gl.vertexAttribPointer(k,3,gl.UNSIGNED_BYTE,true,0,0);
 gl.drawArrays(gl.POINTS,0,D.compte[Math.min(i,D.n)]);gl.disableVertexAttribArray(k)}
 // « + lignes » : les arêtes des triangles par-dessus les points ou le solide, en transparence (les arêtes cachées restent cachées)
 if(document.getElementById('avecLignes').checked&&modeAff!='lignes'){const W=maillageDe('lignes');if(W){gl.useProgram(LA);gl.uniformMatrix4fv(gl.getUniformLocation(LA,'m'),false,m);
  const aa=gl.getAttribLocation(LA,'p');gl.bindBuffer(gl.ARRAY_BUFFER,W.vb);gl.enableVertexAttribArray(aa);gl.vertexAttribPointer(aa,3,gl.FLOAT,false,0,0);
  gl.uniform4f(gl.getUniformLocation(LA,'k'),.6,.85,1,.35);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,W.eb);gl.drawElements(gl.LINES,W.ne,gl.UNSIGNED_INT,0);gl.depthMask(true);gl.disable(gl.BLEND)}}
 gl.useProgram(L);gl.uniformMatrix4fv(gl.getUniformLocation(L,'m'),false,m);a=gl.getAttribLocation(L,'p');gl.enableVertexAttribArray(a);
 gl.bindBuffer(gl.ARRAY_BUFFER,bt);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0);gl.uniform3f(gl.getUniformLocation(L,'k'),.35,.65,1);gl.disable(gl.DEPTH_TEST);gl.drawArrays(gl.LINE_STRIP,0,Math.max(1,i+1));
 if(mc){const o=coin(mc,0,0,0),z=.6,x=z*320/525,y=z*240/525,A=coin(mc,-x,-y,z),B=coin(mc,x,-y,z),C=coin(mc,x,y,z),E=coin(mc,-x,y,z);
  gl.bindBuffer(gl.ARRAY_BUFFER,bf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([...o,...A,...o,...B,...o,...C,...o,...E,...A,...B,...B,...C,...C,...E,...E,...A]),gl.DYNAMIC_DRAW);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0);
  const e=D.etats[i];gl.uniform3f(gl.getUniformLocation(L,'k'),e==0?.97:e==2?1:.25,e==0?.32:e==2?.7:.73,e==0?.29:e==2?.33:.31);gl.drawArrays(gl.LINES,0,16)}
 }
// dessin à la demande (l'auteur : « qu'est-ce qui tue mon GPU ? ») : on ne redessine que si quelque chose a bougé
// (souris, clavier, réglages, lecture), et au plus une fois par seconde sinon, pour attraper les mises à jour internes.
let sale=true,dernierDessin=0;const touchesBas=new Set();
['mousemove','mousedown','mouseup','wheel','change','input','click','resize','pointermove','touchmove'].forEach(e=>addEventListener(e,()=>{sale=true},{passive:true,capture:true}));
addEventListener('keydown',e=>{touchesBas.add(e.code);sale=true},true);addEventListener('keyup',e=>{touchesBas.delete(e.code);sale=true},true);addEventListener('blur',()=>touchesBas.clear());
function boucleDessin(t){if(sale||joue||touchesBas.size||t-dernierDessin>1000){sale=false;dernierDessin=t;dessine()}requestAnimationFrame(boucleDessin)}
const fr=document.getElementById('frise'),fx=fr.getContext('2d');
function frise(){const w=fr.clientWidth,h=26;fr.width=w;fr.height=h;for(let x=0;x<w;x++){const a=Math.floor(x*D.n/w),b=Math.max(a+1,Math.floor((x+1)*D.n/w));let pire=1;for(let i=a;i<b&&i<D.n;i++){if(D.etats[i]==0){pire=0;break}if(D.etats[i]==2)pire=2}
  fx.fillStyle=pire==0?'#f85149':pire==2?'#ffb454':'#3fb950';fx.fillRect(x,6,1,h-6)}
 fx.fillStyle='#58a6ff';for(const g of D.evts.glissements)fx.fillRect(g*w/D.n,0,2,6);
 for(let k=1;k<D.scans.length;k++){fx.fillStyle='#d2a8ff';fx.fillRect(D.quel.indexOf(k)*w/D.n-1,0,3,h)}
 fx.fillStyle='#fff';fx.fillRect(img*w/D.n-1,0,2,h)}
function texte(){const i=Math.floor(img),s=D.heures[Math.min(i,D.n-1)]-(D.quel[Math.min(i,D.n-1)]?D.heures[D.quel.indexOf(D.quel[Math.min(i,D.n-1)])]:0),e=D.etats[Math.min(i,D.n-1)];
 document.getElementById('etat').textContent=(D.scans.length>1?'scan '+(D.quel[Math.min(i,D.n-1)]+1)+' sur '+D.scans.length+' — ':'')+'position '+i+' / '+D.n+' — '+Math.floor(s/60)+' min '+(s%60).toFixed(1).padStart(4,'0')+' s — '+(e==0?'non placée':e==2?'retrouvée par les repères':'suivie')+' — '+D.compte[Math.min(i,D.n)].toLocaleString('fr')+' points';
 const p=D.evts.pertes.find(x=>i>=x[0]&&i<=x[1]);document.getElementById('evt').textContent=p?'suivi perdu de l’image '+p[0]+' à '+p[1]+' (reprise : '+p[2]+')':(D.evts.glissements.some(g=>Math.abs(g-i)<8)?'glissement corrigé ici':'')}
// positions par seconde de scan : 30 si le calcul a pris toutes les images, 15 s'il en a pris une sur deux
const cadence=D.n>1?(D.n-1)/Math.max(.1,D.heures[D.n-1]-D.heures[0]-(D.scans.length-1)):30;
let t0=performance.now(),imgFrise=-1,dFrise=0;function tic(t){const dt=(t-t0)/1000;t0=t;if(joue){img=Math.min(D.n-1,img+dt*cadence*(+document.getElementById('vit').value));if(img>=D.n-1){joue=false;document.getElementById('jouer').textContent='Lecture'}}if(joue||img!==imgFrise||t-dFrise>1000){frise();texte();imgFrise=img;dFrise=t}requestAnimationFrame(tic)}
function bascule(){joue=!joue;if(joue&&img>=D.n-1)img=0;document.getElementById('jouer').textContent=joue?'Pause':'Lecture'}
document.getElementById('jouer').onclick=bascule;document.getElementById('fin').onclick=()=>{img=D.n-1;joue=false;document.getElementById('jouer').textContent='Lecture'};
addEventListener('keydown',e=>{if(typeof dep!='undefined'&&dep){if(e.code.startsWith('Arrow')||e.code.startsWith('Page'))e.preventDefault();return}if(e.code=='KeyP'||e.code=='Enter'){e.preventDefault();bascule()}if(e.code=='ArrowRight')img=Math.min(D.n-1,img+15);if(e.code=='ArrowLeft')img=Math.max(0,img-15)});
let glisse=false;const va=e=>{const r=fr.getBoundingClientRect();img=Math.max(0,Math.min(D.n-1,(e.clientX-r.left)*D.n/r.width))};
// Maj + glisser sur la frise : choisir un intervalle de temps (plage) ; glisser simple : déplacer le rejeu
let plage=null,traceP=false;const posF=e=>{const r=fr.getBoundingClientRect();return Math.max(0,Math.min(D.n-1,Math.round((e.clientX-r.left)*D.n/r.width)))};
fr.onmousedown=e=>{if(e.shiftKey){traceP=true;plage=[posF(e),posF(e)];e.preventDefault()}else{glisse=true;va(e)}};addEventListener('mousemove',e=>{if(traceP){plage[1]=posF(e);img=plage[1]}else if(glisse)va(e)});addEventListener('mouseup',()=>{glisse=false;if(traceP){traceP=false;if(plage[0]>plage[1])plage.reverse();if(plage[1]-plage[0]<2)plage=null;if(typeof corrections=='function')corrections()}});
// navigation : souris comme dans Fusion 360 (molette = zoom, bouton du milieu = déplacer, Maj + milieu ou clic gauche = tourner),
// clavier pour se déplacer dans la pièce : Z Q S D, Espace pour monter, Maj pour descendre, Ctrl pour aller 3 fois plus vite ; doigts sur téléphone
const touches=new Set(),doigts=new Map();let bouton=-1,px=0,py=0,ecartD=0,majuscule=false;c.oncontextmenu=e=>e.preventDefault();c.onmousedown=e=>{if(e.button==1)e.preventDefault()};
function axes(){const f=[-Math.cos(el)*Math.sin(az),-Math.sin(el),Math.cos(el)*Math.cos(az)],s=norm(croix(f,[0,1,0]));return{dr:[-s[0],0,-s[2]],av:norm([f[0],0,f[2]])}}
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);doigts.set(e.pointerId,[e.clientX,e.clientY]);bouton=e.button;majuscule=e.shiftKey;px=e.clientX;py=e.clientY;ecartD=0};
const leve=e=>{doigts.delete(e.pointerId);if(!doigts.size)bouton=-1;ecartD=0};c.onpointerup=leve;c.onpointercancel=leve;
c.onpointermove=e=>{if(!doigts.has(e.pointerId))return;doigts.set(e.pointerId,[e.clientX,e.clientY]);
 if(doigts.size==2){const[a,b]=[...doigts.values()],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(ecartD)dist=Math.max(.3,Math.min(40,dist*ecartD/d));ecartD=d;return}
 const dx=e.clientX-px,dy=e.clientY-py;px=e.clientX;py=e.clientY;
 if(bouton==0||(bouton==1&&(majuscule||e.shiftKey))){az-=dx*.006;el=Math.max(-1.5,Math.min(1.5,el+dy*.006))}
 else{const a=axes(),s=dist*.0015;for(let k=0;k<3;k++)cible[k]-=a.dr[k]*dx*s;cible[1]+=dy*s}};
addEventListener('keydown',e=>{if(e.target.tagName=='INPUT'||e.target.tagName=='SELECT')return;touches.add(e.code);if(e.code=='Space'||e.code=='AltLeft')e.preventDefault()});addEventListener('keyup',e=>{if(e.code=='AltLeft')e.preventDefault()});
addEventListener('keyup',e=>touches.delete(e.code));addEventListener('blur',()=>touches.clear());
let tNav=performance.now();function clavier(){const t=performance.now(),dt=Math.min(.1,(t-tNav)/1000);tNav=t;if(!touches.size||touches.has('AltLeft')||touches.has('AltRight'))return;
 const a=axes(),v=Math.max(.8,dist*.6)*dt*(touches.has('ControlLeft')?3:1),va=(code,vec,sg)=>{if(touches.has(code))for(let k=0;k<3;k++)cible[k]+=vec[k]*v*sg};
 // codes de touches physiques : sur un clavier AZERTY, Z Q S D sont aux places de W A S D
 va('KeyW',a.av,1);va('KeyS',a.av,-1);va('KeyD',a.dr,1);va('KeyA',a.dr,-1);if(typeof dep=='undefined'||!dep){va('ArrowUp',a.av,1);va('ArrowDown',a.av,-1)}else clavierDep(dt);
 if(touches.has('Space'))cible[1]+=v;if(touches.has('ShiftLeft')||touches.has('ShiftRight'))cible[1]-=v}
c.onwheel=e=>{e.preventDefault();dist=Math.max(.3,Math.min(40,dist*Math.exp(e.deltaY*.001)))};
// ---------- sélection : relier ce qu'on voit à l'instant où ça a été scanné ----------
// les points sont rangés par ordre d'apparition : le point n° i est apparu à la position frameDe[i] (D.n = jamais attribué)
const frameDe=new Int32Array(D.k);{let f=0;for(let i=0;i<D.k;i++){while(f<D.n&&D.compte[f]<=i)f++;frameDe[i]=f}}
const col0=col.slice();let sel=[],modeSel=false,trace=null,intervalles=[],marque=-1;
const cadre=document.getElementById('cadre'),info=document.getElementById('selinfo');
function ecran(i){const m=Mvue,x=pos[i*3];if(x!==x)return null;const y=pos[i*3+1],z=pos[i*3+2],w=m[3]*x+m[7]*y+m[11]*z+m[15];if(w<=.05)return null;
 return[((m[0]*x+m[4]*y+m[8]*z+m[12])/w*.5+.5)*c.clientWidth,(1-((m[1]*x+m[5]*y+m[9]*z+m[13])/w*.5+.5))*c.clientHeight,w]}
function heure(i){i=Math.max(0,Math.min(D.n-1,i));const k=D.quel[i],s=D.heures[i]-(k?D.heures[D.quel.indexOf(k)]:0);return(D.scans.length>1?'scan '+(k+1)+', ':'')+Math.floor(s/60)+' min '+String(Math.floor(s%60)).padStart(2,'0')+' s'}
function aller(i){img=Math.max(0,Math.min(D.n-1,i));joue=false;document.getElementById('jouer').textContent='Lecture'}
// pendant qu'on clique des paires de points, la sélection reprend ses vraies couleurs (à peine rosée) : il faut voir le ruban et les objets
// ---------- modes d'affichage ----------
// couleurs réelles ; distance entre le point et la caméra au moment où il a été vu la première fois ; moment de cette prise
// de vue (dégradé du début à la fin du scan) ; lignes des triangles, surface solide, surface solide lissée (maillage.py)
let modeAff='reel',taillePts=1;const colModes={};
function turbo(t){const r=34.61+t*(1172.33-t*(10793.56-t*(33300.12-t*(38394.49-t*14825.05)))),g=23.31+t*(557.33+t*(1225.33-t*(3574.96-t*(1073.77+t*707.56)))),b=27.2+t*(3211.1-t*(15327.97-t*(27814-t*(22569.18-t*6838.66))));return[r,g,b].map(x=>Math.max(0,Math.min(255,x)))}
function arc(t){const h=t*300/60,x=1-Math.abs(h%2-1),i=Math.floor(h)%6,v=[[1,x,0],[x,1,0],[0,1,x],[0,x,1],[x,0,1],[1,0,x]][i];return v.map(c=>40+c*215)}
function couleursMode(md){if(md=='reel'||md=='lignes'||md=='solide'||md=='lisse')return col0;if(colModes[md])return colModes[md];const out=new Uint8Array(col0.length);
 for(let i=0;i<D.k;i++){const f=frameDe[i];let rgb=[90,90,90];
  if(f<D.n){if(md=='dist'){const dx=pos[i*3]-traj[f*3],dy=pos[i*3+1]-traj[f*3+1],dz=pos[i*3+2]-traj[f*3+2];rgb=turbo(Math.min(1,Math.max(0,(Math.hypot(dx,dy,dz)-0.5)/3)))}else rgb=arc(f/D.n)}
  out[i*3]=rgb[0];out[i*3+1]=rgb[1];out[i*3+2]=rgb[2]}
 colModes[md]=out;return out}
const extU=gl.getExtension('OES_element_index_uint'),maillages={};
// cubes (voxels, « comme Minecraft ») : chaque point dessiné en petit cube de la taille de la grille du modèle (D.pas),
// faces éclairées différemment ; un seul cube en mémoire, répété pour chaque point (dessin instancié)
let cubes=false,tailleCube=1;const extI=gl.getExtension('ANGLE_instanced_arrays');
const CS=prog('attribute vec3 v;attribute vec3 nn;attribute vec3 p;attribute vec3 k;uniform mat4 m;uniform float s;varying vec3 c;void main(){gl_Position=m*vec4(p+v*s,1.);float l=.55+.45*max(dot(nn,normalize(vec3(.35,.85,.4))),0.)-(nn.y<-.5?.2:0.);c=k*l;}','precision mediump float;varying vec3 c;void main(){gl_FragColor=vec4(c,1.);}');
const bcube=gl.createBuffer();{const f=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],d=[];for(const n of f){const a=n.findIndex(x=>x!=0),u=(a+1)%3,w=(a+2)%3,q=[[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]];for(const[x,y]of q){const P=[0,0,0];P[a]=n[a]*.5;P[u]=x*.5;P[w]=y*.5;d.push(...P,...n)}}gl.bindBuffer(gl.ARRAY_BUFFER,bcube);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(d),gl.STATIC_DRAW)}
function dessineCubes(m,nb){gl.useProgram(CS);gl.uniformMatrix4fv(gl.getUniformLocation(CS,'m'),false,m);gl.uniform1f(gl.getUniformLocation(CS,'s'),(D.pas||0.02)*tailleCube);
 const v=gl.getAttribLocation(CS,'v'),nn=gl.getAttribLocation(CS,'nn'),p=gl.getAttribLocation(CS,'p'),k=gl.getAttribLocation(CS,'k');
 gl.bindBuffer(gl.ARRAY_BUFFER,bcube);gl.enableVertexAttribArray(v);gl.vertexAttribPointer(v,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(nn);gl.vertexAttribPointer(nn,3,gl.FLOAT,false,24,12);
 gl.bindBuffer(gl.ARRAY_BUFFER,bp);gl.enableVertexAttribArray(p);gl.vertexAttribPointer(p,3,gl.FLOAT,false,0,0);extI.vertexAttribDivisorANGLE(p,1);
 gl.bindBuffer(gl.ARRAY_BUFFER,bc);gl.enableVertexAttribArray(k);gl.vertexAttribPointer(k,3,gl.UNSIGNED_BYTE,true,0,0);extI.vertexAttribDivisorANGLE(k,1);
 extI.drawArraysInstancedANGLE(gl.TRIANGLES,0,36,nb);
 extI.vertexAttribDivisorANGLE(p,0);extI.vertexAttribDivisorANGLE(k,0);for(const x of[v,nn,p,k])gl.disableVertexAttribArray(x)}
const LA=prog('attribute vec3 p;uniform mat4 m;void main(){gl_Position=m*vec4(p,1.);}','precision mediump float;uniform vec4 k;void main(){gl_FragColor=k;}');
const MS=prog('attribute vec3 p;attribute vec3 k;attribute vec3 nn;uniform mat4 m;varying vec3 v;varying vec3 w;void main(){gl_Position=m*vec4(p,1.);v=k;w=nn;}','precision mediump float;varying vec3 v;varying vec3 w;void main(){vec3 n=normalize(w);float l=.3+.7*abs(dot(n,normalize(vec3(.3,.85,.4))));gl_FragColor=vec4(v*l+.06,1.);}');
function maillageDe(md){const cle=md=='lisse'?'lisse':'maillage';if(!D[cle]||!extU)return null;
 if(!maillages[cle]){const s=atob(D[cle]),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);const dv=new DataView(u.buffer),nv=dv.getUint32(0,true),nt=dv.getUint32(4,true);
  const qv=new Int16Array(u.buffer,12,nv*3),pv=new Float32Array(nv*3);for(let i=0;i<nv*3;i++)pv[i]=qv[i]/1000;
  const cv=new Uint8Array(u.buffer,12+nv*6,nv*3),nv8=new Int8Array(u.buffer,12+nv*9,nv*3),iv=new Uint32Array(u.buffer,12+nv*12,nt*3);
  const mk=(type,data)=>{const b=gl.createBuffer();gl.bindBuffer(type,b);gl.bufferData(type,data,gl.STATIC_DRAW);return b};
  maillages[cle]={nv,nt,vb:mk(gl.ARRAY_BUFFER,pv),cb:mk(gl.ARRAY_BUFFER,cv),nb:mk(gl.ARRAY_BUFFER,nv8),ib:mk(gl.ELEMENT_ARRAY_BUFFER,iv),iv,eb:null,ne:0}}
 const M=maillages[cle];
 if(md=='lignes'&&!M.eb){const vu=new Set(),e=[];for(let t=0;t<M.nt;t++)for(let s=0;s<3;s++){let a=M.iv[t*3+s],b=M.iv[t*3+(s+1)%3];if(a>b)[a,b]=[b,a];const key=a*M.nv+b;if(!vu.has(key)){vu.add(key);e.push(a,b)}}
  M.eb=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,M.eb);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(e),gl.STATIC_DRAW);M.ne=e.length}
 return M}
function dessineMaillage(M,m){
 if(modeAff=='lignes'){gl.useProgram(L);gl.uniformMatrix4fv(gl.getUniformLocation(L,'m'),false,m);const a=gl.getAttribLocation(L,'p');gl.bindBuffer(gl.ARRAY_BUFFER,M.vb);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0);
  gl.uniform3f(gl.getUniformLocation(L,'k'),.55,.78,.92);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,M.eb);gl.drawElements(gl.LINES,M.ne,gl.UNSIGNED_INT,0);return}
 gl.useProgram(MS);gl.uniformMatrix4fv(gl.getUniformLocation(MS,'m'),false,m);
 const a=gl.getAttribLocation(MS,'p'),k=gl.getAttribLocation(MS,'k'),nn=gl.getAttribLocation(MS,'nn');
 gl.bindBuffer(gl.ARRAY_BUFFER,M.vb);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0);
 gl.bindBuffer(gl.ARRAY_BUFFER,M.cb);gl.enableVertexAttribArray(k);gl.vertexAttribPointer(k,3,gl.UNSIGNED_BYTE,true,0,0);
 gl.bindBuffer(gl.ARRAY_BUFFER,M.nb);gl.enableVertexAttribArray(nn);gl.vertexAttribPointer(nn,3,gl.BYTE,true,0,0);
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,M.ib);gl.drawElements(gl.TRIANGLES,M.nt*3,gl.UNSIGNED_INT,0);gl.disableVertexAttribArray(k);gl.disableVertexAttribArray(nn)}
{const sm=document.getElementById('mode');for(const o of sm.options){const cle=o.value=='lisse'?'lisse':'maillage';if((o.value=='lignes'||o.value=='solide'||o.value=='lisse')&&!D[cle]){o.disabled=true;o.text+=' (pas calculé)'}}
 sm.onchange=()=>{modeAff=sm.value;peint();sm.blur()};const st=document.getElementById('taille');st.onchange=()=>{cubes=st.value.startsWith('cubes');if(cubes)tailleCube=st.value=='cubes2'?1.8:1;else taillePts=+st.value;st.blur()};
 if(!extI){for(const o of st.options)if(o.value.startsWith('cubes')){o.disabled=true;o.text+=' (navigateur trop ancien)'}}
 const al=document.getElementById('avecLignes');if(!D.maillage){al.disabled=true;al.parentNode.title='Surfaces en triangles pas calculées pour cette version (maillage.py)'}al.onchange=()=>al.blur()}
function peint(){col.set(couleursMode(modeAff));if(paires||dep){/* vraies couleurs, sans aucune teinte : il faut voir exactement ce qu'on aligne */}else for(const i of sel){col[i*3]=255;col[i*3+1]=60;col[i*3+2]=240}gl.bindBuffer(gl.ARRAY_BUFFER,bc);gl.bufferData(gl.ARRAY_BUFFER,col,gl.STATIC_DRAW)}
function resume(){intervalles=[];if(!sel.length){info.innerHTML='<b>Sélection</b><br><span style="color:#8b98a8">Clic sur un point : quand a-t-il été scanné ?<br>Alt + glisser : entourer une zone pour voir quels moments du scan l’ont fabriquée.</span>';return}
 const fr=[];let inconnus=0;for(const i of sel){if(frameDe[i]>=D.n)inconnus++;else fr.push(frameDe[i])}fr.sort((a,b)=>a-b);
 // on regroupe les positions voisines (moins de 2 secondes d'écart) en intervalles de temps
 const trou=Math.round(cadence*2);let a=-1,b=-1,nb=0;for(const x of fr){if(a<0){a=b=x;nb=1}else if(x-b<=trou){b=x;nb++}else{intervalles.push([a,b,nb]);a=b=x;nb=1}}if(a>=0)intervalles.push([a,b,nb]);
 const tri=[...intervalles].sort((p,q)=>q[2]-p[2]).slice(0,10).sort((p,q)=>p[0]-q[0]);
 info.innerHTML='<b>'+sel.length.toLocaleString('fr')+' points sélectionnés</b><br>Ils ont été scannés à ces moments :<br>'+tri.map(t=>'<label><input type="checkbox" class="cint" data-a="'+t[0]+'" data-b="'+t[1]+'" checked> </label><a onclick="aller('+t[0]+')">'+heure(t[0])+(t[1]>t[0]?' → '+heure(t[1]).replace(/^scan \d+, /,''):'')+'</a> · '+t[2].toLocaleString('fr')+' points').join('<br>')
  +(intervalles.length>10?'<br><span style="color:#8b98a8">et '+(intervalles.length-10)+' autres moments plus petits</span>':'')+(inconnus?'<br><span style="color:#8b98a8">'+inconnus.toLocaleString('fr')+' points sans instant connu</span>':'')
  +'<br><span style="color:#8b98a8">Alt + Maj + glisser : ajouter une zone. Alt + Ctrl + glisser : en retirer.</span>'
  +'<br><b style="color:#8fd68f">Retoucher ces points (immédiat, rien d’autre ne bouge)</b><br><button onclick="aplanir()">Aplanir</button> jusqu’à <select id="epais"><option value="0.1">10 cm</option><option value="0.3" selected>30 cm</option><option value="0.6">60 cm</option><option value="99">tout</option></select> du plan <button onclick="supprimer()">Supprimer ces points</button>'
  +'<br><b>Ou corriger la caméra à ces moments (recalcul ensuite)</b><span style="color:#8b98a8"><br>Décoche les moments qui sont bons, puis :</span><br><button onclick="debutDeplacer()">Déplacer au clavier…</button><button onclick="debutDeplacer();if(dep){attendPlan=true;texteDep()}">Mettre dans le plan d’une autre zone…</button><button onclick="ecarter()">Écarter ces moments</button>'}
// mode : 0 = remplace la sélection, 1 = ajoute (Maj), -1 = retire (Ctrl)
function choisir(x0,y0,x1,y1,mode){const vis=D.compte[Math.min(Math.floor(img),D.n)],r=[];for(let i=0;i<vis;i++){const p=ecran(i);if(p&&p[0]>=x0&&p[0]<=x1&&p[1]>=y0&&p[1]<=y1)r.push(i)}
 if(typeof dep!='undefined'&&dep){if(attendPlan){attendPlan=false;poserSurPlan(r)}return}
 if(mode==1){const e=new Set(sel);for(const i of r)e.add(i);sel=[...e]}else if(mode==-1){const e=new Set(r);sel=sel.filter(i=>!e.has(i))}else sel=r;marque=-1;peint();resume()}
function plusProche(x,y){const vis=D.compte[Math.min(Math.floor(img),D.n)];let best=-1,bw=1e9;for(let i=0;i<vis;i++){const p=ecran(i);if(p&&Math.abs(p[0]-x)<5&&Math.abs(p[1]-y)<5&&p[2]<bw){bw=p[2];best=i}}return best}
function pointe(x,y){if(paires){ajoutePaire(x,y);return}const best=plusProche(x,y);
 if(best<0)return;sel=[best];peint();const f=frameDe[best];marque=f<D.n?f:-1;intervalles=[];
 info.innerHTML='<b>Ce point</b><br>'+(f<D.n?'scanné à : <a onclick="aller('+f+')">'+heure(f)+'</a> (position '+f+')<br><span style="color:#8b98a8">Clique sur l’heure pour y placer le rejeu.</span>':'instant inconnu (aucune image ne le voit nettement)')}
const frise0=frise;frise=function(){frise0();const w=fr.clientWidth;if(plage){const a=Math.min(plage[0],plage[1]),b=Math.max(plage[0],plage[1]);fx.fillStyle='#ffe14d99';fx.fillRect(a*w/D.n,0,Math.max(2,(b-a)*w/D.n),fr.clientHeight||26);fx.fillStyle='#ffe14d';fx.fillRect(a*w/D.n,0,2,26);fx.fillRect(b*w/D.n,0,2,26)}fx.fillStyle='#ff5cf0';for(const t of intervalles)fx.fillRect(t[0]*w/D.n,0,Math.max(2,(t[1]-t[0])*w/D.n),6);if(marque>=0)fx.fillRect(marque*w/D.n-1,0,3,26)};
// Alt + glisser (ou le bouton « Sélectionner une zone ») trace le cadre ; un clic sans bouger désigne un point
let appui=null;c.addEventListener('pointerdown',e=>{appui=[e.clientX,e.clientY];if((e.altKey||modeSel)&&e.button==0){trace=[e.clientX,e.clientY];e.stopImmediatePropagation();c.setPointerCapture(e.pointerId)}},true);
c.addEventListener('pointermove',e=>{if(!trace)return;e.stopImmediatePropagation();const x=Math.min(trace[0],e.clientX),y=Math.min(trace[1],e.clientY);cadre.style.cssText='display:block;left:'+x+'px;top:'+y+'px;width:'+Math.abs(e.clientX-trace[0])+'px;height:'+Math.abs(e.clientY-trace[1])+'px'},true);
c.addEventListener('pointerup',e=>{if(trace){e.stopImmediatePropagation();cadre.style.display='none';const t=trace;trace=null;if(Math.abs(e.clientX-t[0])>4&&Math.abs(e.clientY-t[1])>4)choisir(Math.min(t[0],e.clientX),Math.min(t[1],e.clientY),Math.max(t[0],e.clientX),Math.max(t[1],e.clientY),(e.shiftKey||ajoute)?1:(e.ctrlKey?-1:0));
  if(modeSel){modeSel=false;document.getElementById('bsel').style.background=''}return}
 if(appui&&e.button==0&&Math.hypot(e.clientX-appui[0],e.clientY-appui[1])<4)pointe(e.clientX,e.clientY)},true);
let ajoute=false;document.getElementById('bsel').onclick=()=>{modeSel=!modeSel;ajoute=modeSel&&sel.length>0;document.getElementById('bsel').style.background=modeSel?'#7a2f74':''};
document.getElementById('bdesel').onclick=()=>{if(dep)abandonDep();sel=[];marque=-1;paires=null;reperes();peint();resume()};
// ---------- déplacer la sélection en direct, au clavier ----------
// La sélection bouge d'un bloc sous les yeux ; on la pose au mieux, on valide, puis « Recalculer le modèle » fait le vrai travail
// (ce sont les images de ces moments du scan qui sont déplacées d'autant, donc aussi ce qu'elles voyaient hors de la sélection).
let dep=null;
function rotAxe(u,a){const c=Math.cos(a),s=Math.sin(a),t=1-c,[x,y,z]=u;return[t*x*x+c,t*x*y-s*z,t*x*z+s*y,t*x*y+s*z,t*y*y+c,t*y*z-s*x,t*x*z-s*y,t*y*z+s*x,t*z*z+c]}
function mul3(A,B){const r=new Array(9);for(let i=0;i<3;i++)for(let j=0;j<3;j++)r[i*3+j]=A[i*3]*B[j]+A[i*3+1]*B[3+j]+A[i*3+2]*B[6+j];return r}
function debutDeplacer(){gardes=coches();if(!gardes.length){alert('Aucun moment coché.');return}const idx=Int32Array.from(sel),p0=new Float32Array(idx.length*3),c0=[0,0,0];
 for(let k=0;k<idx.length;k++){for(let j=0;j<3;j++){p0[k*3+j]=pos[idx[k]*3+j];c0[j]+=pos[idx[k]*3+j]/idx.length}}
 attendPlan=false;dernierPlan='';dep={t:[0,0,0],R:[1,0,0,0,1,0,0,0,1],c:c0,idx,p0,angle:0};peint();texteDep()}
function poseDep(){const{t,R,c:cc,idx,p0}=dep;for(let k=0;k<idx.length;k++){const x=p0[k*3]-cc[0],y=p0[k*3+1]-cc[1],z=p0[k*3+2]-cc[2],o=idx[k]*3;
  pos[o]=R[0]*x+R[1]*y+R[2]*z+cc[0]+t[0];pos[o+1]=R[3]*x+R[4]*y+R[5]*z+cc[1]+t[1];pos[o+2]=R[6]*x+R[7]*y+R[8]*z+cc[2]+t[2]}
 gl.bindBuffer(gl.ARRAY_BUFFER,bp);gl.bufferData(gl.ARRAY_BUFFER,pos,gl.DYNAMIC_DRAW);texteDep()}
function texteDep(){const t=dep.t,d=Math.hypot(...t)*100,ang=Math.acos(Math.max(-1,Math.min(1,(dep.R[0]+dep.R[4]+dep.R[8]-1)/2)))*180/Math.PI;
 info.innerHTML='<b>Déplacer '+dep.idx.length.toLocaleString('fr')+' points ('+gardes.length+' moment(s))</b><br>'
  +'<b>Flèches</b> : glisser à plat (selon la vue)<br><b>Page préc. / Page suiv.</b> : monter / descendre<br><b>A / E</b> : tourner à plat — <b>R / F</b> : basculer — <b>T / G</b> : pencher<br><b>Ctrl</b> maintenu : mouvement fin<br>'
  +'<button onclick="attendPlan=true;dernierPlan=\'\';texteDep()">Mettre dans le même plan qu’une autre zone…</button><br>'+(attendPlan?'<span style="color:#ff9bf5">Maintenant : Alt + glisser sur un bout de la BONNE surface (le mur ou le plafond qui sert de référence).</span><br>':'')+(dernierPlan?'<span style="color:#8fd68f">'+dernierPlan+'</span><br>':'')
  +'<span style="color:#ffe14d">Décalage : '+d.toFixed(1)+' cm — rotation : '+ang.toFixed(1)+'°</span><br>'
  +'<button onclick="validerDep()"'+(d<.3&&ang<.2?' disabled':'')+'>Valider le déplacement</button><button onclick="dep.t=[0,0,0];dep.R=[1,0,0,0,1,0,0,0,1];poseDep()">Remettre à zéro</button><button onclick="abandonDep()">Abandonner</button>'}
function abandonDep(){attendPlan=false;dernierPlan='';dep.t=[0,0,0];dep.R=[1,0,0,0,1,0,0,0,1];poseDep();dep=null;peint();resume()}
async function validerDep(){const{t,R,c:cc}=dep,g=[R[0],R[1],R[2],cc[0]+t[0]-(R[0]*cc[0]+R[1]*cc[1]+R[2]*cc[2]),R[3],R[4],R[5],cc[1]+t[1]-(R[3]*cc[0]+R[4]*cc[1]+R[5]*cc[2]),R[6],R[7],R[8],cc[2]+t[2]-(R[6]*cc[0]+R[7]*cc[1]+R[8]*cc[2]),0,0,0,1];
 const d=Math.hypot(...t)*100,ang=Math.acos(Math.max(-1,Math.min(1,(R[0]+R[4]+R[8]-1)/2)))*180/Math.PI;
 if(await envoie({type:'deplacer',intervalles:gardes,G_page:g,detail:'placé à la main : '+d.toFixed(0)+' cm, '+ang.toFixed(1)+'°'})){dep=null;sel=[];peint();resume();corrections();info.innerHTML='<b>Déplacement enregistré</b><br>Le morceau reste affiché à sa nouvelle place. Tu peux en corriger d’autres, puis cliquer <b>« Recalculer le modèle »</b> (panneau de gauche) pour le vrai résultat.'}}
function clavierDep(dt){if(!dep)return false;const a=axes(),fin=touches.has('ControlLeft')||touches.has('ControlRight'),v=(fin?.03:.18)*dt,w=(fin?2:14)*Math.PI/180*dt;let bouge=false;
 const tr=(code,vec,sg)=>{if(touches.has(code)){for(let k=0;k<3;k++)dep.t[k]+=vec[k]*v*sg;bouge=true}},ro=(code,axe,sg)=>{if(touches.has(code)){dep.R=mul3(rotAxe(axe,w*sg),dep.R);bouge=true}};
 tr('ArrowRight',a.dr,1);tr('ArrowLeft',a.dr,-1);tr('ArrowUp',a.av,1);tr('ArrowDown',a.av,-1);tr('PageUp',[0,1,0],1);tr('PageDown',[0,1,0],-1);
 // codes physiques : sur un clavier AZERTY, A est à la place de Q
 ro('KeyQ',[0,1,0],1);ro('KeyE',[0,1,0],-1);ro('KeyR',a.dr,1);ro('KeyF',a.dr,-1);ro('KeyT',a.av,1);ro('KeyG',a.av,-1);
 if(bouge)poseDep();return true}
// ---------- mettre la sélection dans le même plan qu'une autre zone (calcul immédiat, dans la page) ----------
// plan d'un lot de points : centre + direction de plus faible épaisseur (plus petit vecteur propre de la covariance, par Jacobi)
function planDe(ids,src){const pas=Math.max(1,Math.floor(ids.length/6000));let pts=[];for(let k=0;k<ids.length;k+=pas){const o=ids[k]*3;pts.push([src[o],src[o+1],src[o+2]])}
 let c=[0,0,0],nrm=[0,1,0];for(let passe=0;passe<3;passe++){c=[0,0,0];for(const p of pts)for(let j=0;j<3;j++)c[j]+=p[j]/pts.length;
  const A=[[0,0,0],[0,0,0],[0,0,0]];for(const p of pts){const d=[p[0]-c[0],p[1]-c[1],p[2]-c[2]];for(let i=0;i<3;i++)for(let j=0;j<3;j++)A[i][j]+=d[i]*d[j]}
  const V=[[1,0,0],[0,1,0],[0,0,1]];for(let it=0;it<30;it++){let p=0,q=1,m=Math.abs(A[0][1]);if(Math.abs(A[0][2])>m){m=Math.abs(A[0][2]);p=0;q=2}if(Math.abs(A[1][2])>m){m=Math.abs(A[1][2]);p=1;q=2}if(m<1e-12)break;
   const th=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),cs=Math.cos(th),sn=Math.sin(th);
   for(let k=0;k<3;k++){const a=A[k][p],b=A[k][q];A[k][p]=cs*a-sn*b;A[k][q]=sn*a+cs*b}for(let k=0;k<3;k++){const a=A[p][k],b=A[q][k];A[p][k]=cs*a-sn*b;A[q][k]=sn*a+cs*b}
   for(let k=0;k<3;k++){const a=V[k][p],b=V[k][q];V[k][p]=cs*a-sn*b;V[k][q]=sn*a+cs*b}}
  let j=0;if(A[1][1]<A[j][j])j=1;if(A[2][2]<A[j][j])j=2;nrm=[V[0][j],V[1][j],V[2][j]];
  // on écarte ce qui dépasse du plan (un meuble pris dans le cadre, un autre mur) et on recommence
  const ec=pts.map(p=>Math.abs((p[0]-c[0])*nrm[0]+(p[1]-c[1])*nrm[1]+(p[2]-c[2])*nrm[2])),tri=[...ec].sort((a,b)=>a-b),seuil=Math.max(.02,tri[Math.floor(tri.length*.7)]*1.5);
  const garde=pts.filter((p,k)=>ec[k]<=seuil);if(garde.length<50||garde.length==pts.length)break;pts=garde}
 return{c,n:nrm,nb:pts.length}}
let attendPlan=false,dernierPlan='';
function poserSurPlan(ref){const moi=new Set(dep.idx),r=ref.filter(i=>!moi.has(i));if(r.length<50){dernierPlan='Zone de référence trop petite (il faut entourer un bout de la BONNE surface, hors de la sélection).';texteDep();return}
 const B=planDe(r,pos),A=planDe(Array.from(dep.idx),pos);let nB=B.n;if(A.n[0]*nB[0]+A.n[1]*nB[1]+A.n[2]*nB[2]<0)nB=nB.map(x=>-x);
 const ax=croix(A.n,nB),s=Math.hypot(...ax),ang=Math.atan2(s,A.n[0]*nB[0]+A.n[1]*nB[1]+A.n[2]*nB[2]);
 if(s>1e-6)dep.R=mul3(rotAxe(ax.map(x=>x/s),ang),dep.R);
 // la rotation se fait autour du centre de la sélection : il reste à la glisser le long de la perpendiculaire jusqu'au plan
 const cc=[dep.c[0]+dep.t[0],dep.c[1]+dep.t[1],dep.c[2]+dep.t[2]],d=(cc[0]-B.c[0])*nB[0]+(cc[1]-B.c[1])*nB[1]+(cc[2]-B.c[2])*nB[2];for(let k=0;k<3;k++)dep.t[k]-=d*nB[k];
 dernierPlan='Mis dans le même plan : tourné de '+(ang*180/Math.PI).toFixed(1)+'°, rapproché de '+Math.abs(d*100).toFixed(1)+' cm. Il reste à le glisser le long du plan avec les flèches.';poseDep()}
// ---------- retouches : on corrige directement les points du modèle (aucun recalcul, rien ne bouge ailleurs) ----------
// Aplanir : les points sélectionnés sont rabattus sur leur plan moyen. Supprimer : ils disparaissent du modèle.
// Chaque retouche est enregistrée aussitôt par le service (fichier retouche-<nom>.dat du scan) et rechargée à l'ouverture.
const piles=[];let nbMorts=0;const nomModele=D.base+(D.edite?'-edite':'');
function vivant(i){return pos[i*3]===pos[i*3]}
async function sauveRetouche(){const q=new Int16Array(D.k*3);for(let i=0;i<D.k;i++){if(vivant(i)){q[i*3]=Math.round(pos[i*3]*1000);q[i*3+1]=Math.round(pos[i*3+1]*1000);q[i*3+2]=Math.round(pos[i*3+2]*1000)}else{q[i*3]=q[i*3+1]=q[i*3+2]=-32768}}
 if(!service)return;try{await fetch('/api/retouche?dossier='+D.dossier+'&nom='+nomModele,{method:'POST',body:q.buffer})}catch(x){}}
function envoiePos(){gl.bindBuffer(gl.ARRAY_BUFFER,bp);gl.bufferData(gl.ARRAY_BUFFER,pos,gl.DYNAMIC_DRAW)}
function memorise(ids,quoi){const a=new Float32Array(ids.length*3);for(let k=0;k<ids.length;k++){a[k*3]=pos[ids[k]*3];a[k*3+1]=pos[ids[k]*3+1];a[k*3+2]=pos[ids[k]*3+2]}piles.push({ids:Int32Array.from(ids),a,quoi})}
function aplanir(){if(sel.length<50){alert('Sélectionne d’abord des bouts d’une même surface plate.');return}const ep=+document.getElementById('epais').value,P=planeOuPlan(sel),n=P.n,c0=P.c,touche=[];
 for(const i of sel){const d=(pos[i*3]-c0[0])*n[0]+(pos[i*3+1]-c0[1])*n[1]+(pos[i*3+2]-c0[2])*n[2];if(Math.abs(d)<=ep)touche.push(i)}
 memorise(touche,'aplani');let somme=0;for(const i of touche){const d=(pos[i*3]-c0[0])*n[0]+(pos[i*3+1]-c0[1])*n[1]+(pos[i*3+2]-c0[2])*n[2];somme+=Math.abs(d);pos[i*3]-=d*n[0];pos[i*3+1]-=d*n[1];pos[i*3+2]-=d*n[2]}
 envoiePos();sauveRetouche();const laisses=sel.length-touche.length;sel=[];peint();resume();
 info.innerHTML='<b>Aplani</b><br>'+touche.length.toLocaleString('fr')+' points rabattus sur leur plan moyen (ils en étaient à '+(somme/Math.max(1,touche.length)*100).toFixed(1)+' cm en moyenne).'+(laisses?'<br>'+laisses.toLocaleString('fr')+' points laissés en place : ils étaient à plus de '+(ep*100)+' cm du plan (un meuble, un autre mur).':'')+'<br><button onclick="annuleRetouche()">Annuler cette retouche</button>';etatRetouches()}
function planeOuPlan(ids){return planDe(ids,pos)}
function supprimer(){if(!sel.length)return;memorise(sel,'supprimé');for(const i of sel){pos[i*3]=pos[i*3+1]=pos[i*3+2]=NaN}nbMorts+=sel.length;const nb=sel.length;envoiePos();sauveRetouche();sel=[];peint();resume();
 info.innerHTML='<b>Supprimé</b><br>'+nb.toLocaleString('fr')+' points retirés du modèle.<br><button onclick="annuleRetouche()">Annuler cette retouche</button>';etatRetouches()}
function annuleRetouche(){const p=piles.pop();if(!p)return;for(let k=0;k<p.ids.length;k++){const i=p.ids[k];if(!vivant(i))nbMorts--;pos[i*3]=p.a[k*3];pos[i*3+1]=p.a[k*3+1];pos[i*3+2]=p.a[k*3+2]}envoiePos();sauveRetouche();info.innerHTML='<b>Retouche annulée</b> ('+p.quoi+', '+p.ids.length.toLocaleString('fr')+' points).';etatRetouches()}
function etatRetouches(){const z=document.getElementById('ret');if(z)z.innerHTML='<b>Retouches des points</b> : '+piles.length+' à annuler'+(nbMorts?', '+nbMorts.toLocaleString('fr')+' points supprimés':'')+'<br><button onclick="annuleRetouche()"'+(piles.length?'':' disabled')+'>Annuler la dernière retouche</button><button onclick="toutRetablir()">Tout rétablir</button>'}
async function toutRetablir(){if(!confirm('Revenir au modèle sans aucune retouche de points ?'))return;if(service)await fetch('/api/retouche?dossier='+D.dossier+'&nom='+nomModele+'&effacer=1',{method:'POST',body:''});location.reload()}
async function chargeRetouche(){if(!service)return;try{const r=await fetch('/api/retouche?dossier='+D.dossier+'&nom='+nomModele,{cache:'no-store'});if(!r.ok)return;const b=await r.arrayBuffer();if(b.byteLength!=D.k*6)return;const q=new Int16Array(b);
  for(let i=0;i<D.k;i++){if(q[i*3]==-32768&&q[i*3+1]==-32768){pos[i*3]=pos[i*3+1]=pos[i*3+2]=NaN;nbMorts++}else{pos[i*3]=q[i*3]/1000;pos[i*3+1]=q[i*3+1]/1000;pos[i*3+2]=q[i*3+2]/1000}}envoiePos();etatRetouches()}catch(x){}}
// ---------- corrections : écarter ou déplacer des moments du scan, puis recalculer ----------
const service=location.protocol.startsWith('http');let paires=null,gardes=[],echant=[];
const zr=document.getElementById('reperes'),zc=document.getElementById('corr');
function coches(){return[...document.querySelectorAll('.cint')].filter(x=>x.checked).map(x=>[Math.max(0,+x.dataset.a-6),Math.min(D.n-1,+x.dataset.b+6)])}
function reperes(){zr.innerHTML='';if(!paires)return;const tous=[];paires.de.forEach((p,k)=>tous.push([p,'#ff5cf0',k+1]));paires.vers.forEach((p,k)=>tous.push([p,'#ffe14d',k+1]));
 for(const[p,coul,k]of tous){const m=Mvue,w=m[3]*p[0]+m[7]*p[1]+m[11]*p[2]+m[15];if(w<=.05)continue;const el2=document.createElement('div');el2.className='rep';el2.style.background=coul;el2.textContent=k;
  el2.style.left=((m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12])/w*.5+.5)*c.clientWidth+'px';el2.style.top=(1-((m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13])/w*.5+.5))*c.clientHeight+'px';zr.appendChild(el2)}}
setInterval(reperes,60);
// le panneau des corrections se range sous le titre, quelle que soit sa hauteur
setInterval(()=>{const h=document.getElementById('info').getBoundingClientRect().bottom+8;zc.style.top=h+'px';zc.style.maxHeight=Math.max(120,innerHeight-h-(document.getElementById('bas').offsetHeight+16))+'px';zc.style.overflowY='auto'},300);
function textePaires(){const a=paires.de.length,b=paires.vers.length,quoi=['rien encore','un simple décalage','décalage et rotation à plat','tout, même si le morceau est penché'][Math.min(b,3)];
 info.innerHTML='<b>Déplacer '+gardes.length+' moment(s)</b><br>'+(a==b?'Clique un point <span style="color:#ff5cf0">sur le morceau mal placé</span> (rose n° '+(a+1)+').':'Clique maintenant <span style="color:#ffe14d">l’endroit où ce point devrait être</span> (jaune n° '+a+').')
  +'<br>Paires complètes : '+b+' → corrige '+quoi+'.<br><span style="color:#8b98a8">La sélection a repris ses vraies couleurs, à peine rosée.</span><br><button onclick="validerPaires()"'+(b<1||a!=b?' disabled':'')+'>Valider le déplacement</button><button onclick="retirePaire()">Retirer le dernier point</button><button onclick="paires=null;reperes();peint();resume()">Abandonner</button>'}
function debutPaires(){gardes=coches();if(!gardes.length){alert('Aucun moment coché.');return}echant=[];const pas=Math.max(1,Math.floor(sel.length/1500));for(let k=0;k<sel.length;k+=pas){const i=sel[k];echant.push([pos[i*3],pos[i*3+1],pos[i*3+2]])}
 paires={de:[],vers:[]};peint();textePaires()}
function ajoutePaire(x,y){const i=plusProche(x,y);if(i<0)return;const p=[pos[i*3],pos[i*3+1],pos[i*3+2]];(paires.de.length==paires.vers.length?paires.de:paires.vers).push(p);textePaires()}
function retirePaire(){(paires.de.length>paires.vers.length?paires.de:paires.vers).pop();textePaires()}
async function envoie(op){if(!service){alert('Pour corriger, ouvre cette page par le service :\nhttp://127.0.0.1:8765/rejeu?dossier='+D.dossier+'&nom='+D.base);return false}
 const r=await fetch('/api/edition',{method:'POST',body:JSON.stringify({dossier:D.dossier,nom:D.base,op})});const j=await r.json();if(j.erreur){alert(j.erreur);return false}return true}
async function validerPaires(){if(await envoie({type:'deplacer',intervalles:gardes,paires_de:paires.de,paires_vers:paires.vers,echantillon:echant})){paires=null;reperes();sel=[];peint();resume();corrections()}}
async function ecarter(){const g=coches();if(!g.length){alert('Aucun moment coché.');return}if(await envoie({type:'ecarter',intervalles:g})){sel=[];peint();resume();corrections()}}
async function corrections(){if(!service){zc.innerHTML='<span style="color:#8b98a8">Lecture seule. Pour corriger : ouvrir par le service,<br>http://127.0.0.1:8765/rejeu?dossier='+D.dossier+'&nom='+D.base+'</span>';return}
 try{const l=await(await fetch('/api/edition?dossier='+D.dossier+'&nom='+D.base,{cache:'no-store'})).json(),av=await(await fetch('/api/refonte?dossier='+D.dossier+'&nom='+D.base,{cache:'no-store'})).json();
  const cours=av.etat&&av.etat!='terminé'&&av.etat!='erreur'&&av.etat!='aucune';
  // combien de corrections ne sont pas encore dans le modèle affiché, et combien le recalcul en cours en a pris
  const dans=D.edite?(D.appliquees===undefined?l.length:D.appliquees):0,attente=Math.max(0,l.length-dans),pris=av.corrections===undefined?l.length:av.corrections;
  const tete='<b>'+l.length+' correction(s)</b>'+(D.edite?' — modèle corrigé affiché':'')+(attente&&!cours?'<br><span style="color:#ffe14d"><b>'+attente+' correction(s) pas encore dans le modèle</b> : clique « Recalculer le modèle ».</span>':'')+(cours&&pris<l.length?'<br><span style="color:#ffe14d">Ce recalcul a démarré avant tes '+(l.length-pris)+' dernière(s) correction(s) : il faudra le relancer quand il aura fini.</span>':'')+(cours?'':'<br><button onclick="recalculer()"'+(l.length?'':' disabled')+'>Recalculer le modèle</button><button onclick="annulerDerniere()"'+(l.length?'':' disabled')+'>Annuler la dernière</button>');
  zc.innerHTML=tete+'<br><span style="color:#8b98a8">Liste (molette pour défiler) :</span>'+l.map((o,k)=>'<br>'+(k+1)+'. '+(o.type=='lisser'?'téléportations lissées':(o.type=='ecarter'?'écarté':'déplacé')+' : '+(o.intervalles||[]).length+' moment(s)')+(o.detail?'<br><span style="color:#8b98a8">'+o.detail+'</span>':'')).join('')
   +'<br><b>Trajet de la caméra</b><br><button onclick="lisserSauts()">Lisser les téléportations</button><span style="color:#8b98a8"><br>Une main ne saute pas de 15 cm en une image : les sauts sont répartis sur les images d’avant, les fausses excursions écartées.</span>'
   +'<br><b>Intervalle de temps</b> <span style="color:#8b98a8">(Maj + glisser sur la frise, ou les deux boutons)</span><br><button onclick="plage=[Math.floor(img),plage?Math.max(plage[1],Math.floor(img)+2):Math.min(D.n-1,Math.floor(img)+30)];corrections()">Début ici</button><button onclick="plage=[plage?Math.min(plage[0],Math.floor(img)-2):Math.max(0,Math.floor(img)-30),Math.floor(img)];corrections()">Fin ici</button>'
   +(plage?'<br><span style="color:#ffe14d">'+heure(plage[0])+' → '+heure(plage[1]).replace(/^scan \d+, /,'')+' ('+(plage[1]-plage[0]+1)+' positions)</span><br><button onclick="ecarterPlage()">Écarter cet intervalle</button><button onclick="plage=null;corrections()">Oublier</button>':'')
   +'<br><span style="color:#8b98a8">Place le rejeu sur un instant (clic sur la frise), puis :</span><br><button onclick="couper(1)">Écarter tout ce qui suit cet instant</button><button onclick="couper(-1)">Écarter tout ce qui précède</button>'+(cours?'<br><span style="color:#ffb454">Recalcul en cours : '+av.etat+(av.total?' '+Math.round(100*av.image/av.total)+' %':'')+'</span>':'')
   +(av.etat=='erreur'?'<br><span style="color:#f85149">Erreur : '+av.detail+'</span>':'');
  if(cours)setTimeout(corrections,2000);else if(attendFin&&av.etat=='terminé'){location.reload()}}catch(x){zc.textContent='service injoignable'}}
// écarter la fin (ou le début) du scan à partir de l'instant où le rejeu est placé
async function couper(sens){const i=Math.floor(img),a=sens>0?i:0,b=sens>0?D.n-1:i;if(b<=a)return;if(!confirm((sens>0?'Écarter tout ce qui a été scanné APRÈS ':'Écarter tout ce qui a été scanné AVANT ')+heure(i)+' ('+(b-a+1)+' positions) ?\nRien n’est supprimé : c’est une correction, annulable.'))return;
 if(await envoie({type:'ecarter',intervalles:[[a,b]],detail:(sens>0?'tout après ':'tout avant ')+heure(i)}))corrections()}
async function ecarterPlage(){if(!plage)return;const p=plage;if(await envoie({type:'ecarter',intervalles:[[p[0],p[1]]],detail:'de '+heure(p[0])+' à '+heure(p[1]).replace(/^scan \d+, /,'')})){plage=null;corrections()}}
async function lisserSauts(){const l=await(await fetch('/api/edition?dossier='+D.dossier+'&nom='+D.base,{cache:'no-store'})).json();if(l.length&&l[l.length-1].type=='lisser'){alert('Le lissage est déjà dans la liste (une fois suffit). Il sera appliqué au prochain « Recalculer le modèle ».');return}if(await envoie({type:'lisser'})){await corrections();alert('Lissage ajouté à la liste. Il sera appliqué au prochain « Recalculer le modèle ».')}}
let attendFin=false;async function recalculer(){attendFin=true;await fetch('/api/refondre?dossier='+D.dossier+'&nom='+D.base);setTimeout(corrections,1500)}
async function annulerDerniere(){await fetch('/api/edition',{method:'POST',body:JSON.stringify({dossier:D.dossier,nom:D.base,annuler:true})});corrections()}
corrections();etatRetouches();chargeRetouche();
{const m=D.dossier.match(/(\d+)-(\d+)-(\d+)_(\d+)h(\d+)/),du=D.heures[D.n-1]||0,t=document.getElementById('titre');
 t.innerHTML='<span style="font-size:19px;color:#ffe14d">'+(D.etiquette||'Scan')+'</span><br><span style="font-weight:400">'+(m?'du '+m[3]+'/'+m[2]+' à '+(+m[4])+' h '+m[5]+' — ':'')+'durée '+Math.floor(du/60)+' min '+String(Math.floor(du%60)).padStart(2,'0')+' s'+(D.edite?' — <b style="color:#8fd68f">modèle corrigé</b>':'')+(D.base&&D.base!='scan'?' — version <b>'+D.base+'</b>':'')+'</span>';document.title=(D.etiquette||'Scan').split(':')[0]+(D.base&&D.base!='scan'?' — version « '+D.base+' »':'')+' — éditeur'}img=0;requestAnimationFrame(boucleDessin);requestAnimationFrame(tic);
</script></body></html>"""

if __name__ == "__main__":
    main()
