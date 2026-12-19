"""Отрисовка экспорта studio/build.py в контексте OpenGL окна Qt."""
from time import monotonic
import json
import math
import struct
from io import BytesIO

import moderngl as gl
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from PySide6.QtGui import QOpenGLContext

from .music import ASSETS
from .change import PARK

# Программы для графического процессора. Материалы GLB заданы в линейном RGB.
VERTEX = """
#version 330
uniform mat4 vp, model;
in vec3 pos, normal;
in vec2 uv;
out vec3 p, n, radial, localPos;
out vec2 tex;
void main(){
    localPos=pos;
    p=(model*vec4(pos,1)).xyz;
    n=mat3(model)*normal;
    radial=mat3(model)*vec3(pos.x,0,pos.z);
    tex=uv;
    gl_Position=vp*vec4(p,1);
}
"""
FRAGMENT = """
#version 330
in vec3 p,n,radial,localPos;
uniform float rimOffset;
uniform sampler2D groove;
uniform float phaseLight;
uniform sampler2D environment;
uniform float rpmMode;
uniform bool recordPart;
uniform vec4 shadowA, shadowB;
in vec2 tex;
uniform vec3 eye, base, leftLight, rightLight;
uniform float metal, rough;
uniform int kind;
uniform sampler2D surface;
out vec4 color;
vec3 light(vec3 N, vec3 V, vec3 L, vec3 tint, vec3 c){
    L=normalize(L);
    float shine=pow(max(dot(N,normalize(V+L)),0.),mix(110.,5.,rough));
    return tint*(c*max(dot(N,L),0.)*.52+shine*mix(vec3(.12),c+.18,metal));
}
void main(){
    if(recordPart && length(localPos.xz)<.036) discard;
    vec3 N=normalize(n), V=normalize(eye-p);
    vec3 c=base;
    if(kind>0)c*=pow(texture(surface,tex).rgb,vec3(2.2));
    vec3 a=c*(.24+.14*N.y);
    a+=light(N,V,vec3(2,6,3),vec3(1,.96,.91),c);
    a+=light(N,V,vec3(-6,4,-4),leftLight*1.6,c);
    a+=light(N,V,vec3(6,3,-3),rightLight*1.4,c);
    vec3 r=reflect(-V,N);
    a+=metal*(.06+c)*pow(abs(r.y),8.);
    vec2 reflected=clamp(vec2(.5+.43*r.x,.38-.3*r.y),.01,.99);
    a+=metal*texture(environment,reflected).rgb*.10*(1.+.25*sin(phaseLight+r.x*3.));
    if(rpmMode>.5 && abs(p.z-1.65)<.025 && p.y>.727 && p.y<.745){
        float u = p.x-(p.x<0.?-3.37:3.37);
        if(abs(u+1.51)<.05)a=vec3(1.,.25,.02);
        if(abs(u+1.73)<.05)a=vec3(.10);
    }
    if(kind==3 && localPos.y<.9){
        // Четыре ряда по 152 метки из studio/build.py.
        float row=(localPos.y-.765)/.0237;
        float k=clamp(round(row),0.,3.);
        float y=abs(row-k);
        float phase=atan(localPos.x,localPos.z)/6.2831853;
        float x=fract(phase*152.+rimOffset+k*.5+.5)-.5;
        float radius=k==1. ? .48 : .32;
        float d=length(vec2(x*2.35,y));
        float aa=clamp(fwidth(d)*.5,.025,.35);
        float mask=1.-smoothstep(radius-aa,radius+aa,d);
        a=mix(vec3(.012),vec3(.58,.57,.62)+a*.45,mask);
    }
    if(kind==2){
        float flare=pow(1.-abs(dot(V,normalize(radial))),7.);
        float ring=length(radial)*630.;
        float grooves=.78+.22*sin(ring)*(1.-smoothstep(1.,3.,fwidth(ring)));
        float level = texture(groove,vec2(clamp((1.44-length(radial))/.84,0.,1.),.5)).r;
        a*=.84+.4*level;
        a=.54*a+vec3(.26,.31,.41)*flare*(.12+c.r*16.)*grooves;
    }
    if(kind==4){
        vec2 edge=min(tex,1.-tex);
        float seam=min(edge.x,edge.y);
        a=a*.82+c*.29+vec3(.07)*(1.-smoothstep(.0,.005,seam));
        a*=.82+.18*smoothstep(.0,.017,seam);
    }
    if(p.y<.9 && !recordPart){
        vec4 shadow=p.x<0. ? shadowA : shadowB;
        float d=length(p.xz-vec2(shadow.x,0.));
        float blur=.05+.36*shadow.y;
        float shade=1.-smoothstep(1.5-blur,1.5+blur,d);
        float paper=max(abs(p.x-shadow.z),abs(p.z));
        shade=max(shade,1.-smoothstep(1.55-blur,1.55+blur,paper));
        a*=1.-shade*shadow.w;
    }
    if(kind==-1)a=base*1.5;
    color=vec4(pow(max(a,vec3(0)),vec3(1./2.2)),1);
}
"""
SKY_VERTEX = """
#version 330
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
SKY = """
#version 330
in vec2 uv;
uniform sampler2D panorama;
uniform vec2 scale;
uniform float side, crop;
uniform int theme;
uniform float age;
float hash(vec2 p){return fract(sin(dot(p,vec2(74.5,123.7)))*25345.34);}
float noise2(vec2 p){
    vec2 f=fract(p),i=floor(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
               mix(hash(i+vec2(0,1)),hash(i+vec2(1)),f.x),f.y);
}
out vec4 color;
void main(){
    vec2 pos=vec2((uv.x-.5+.5*side)*scale.x, (1.-uv.y)*scale.y);
    vec2 sampleUV=vec2(.5+pos.x,crop+pos.y);
    vec3 scene=texture(panorama,sampleUV).rgb;
    vec2 q=vec2(pos.x,1.-uv.y);
    if(theme==3 || theme==6){
        vec2 pane=vec2(q.x*110.,q.y*9.-age*1.5);
        pane.y+=hash(vec2(floor(pane.x),1.))*80.;
        float rain=pow(max(0.,1.-abs(fract(pane.x)-.5)*4.),2.)*pow(fract(pane.y),12.);
        scene=theme==3 ? scene*vec3(.54,.67,.92) : scene*vec3(1.3,.3,1.25);
        scene+=rain*vec3(.22,.26,.4);
        if(theme==3){
            scene+=vec3(.32,.14,.04)*exp(-length(q-vec2(-.32,.1))*8.);
            if(abs(fract(q.x*4.+.5)-.5)<.017)scene*=.07;
        }else{
            for(int j=0;j<10;j++){
                float x=hash(vec2(j,3.))-.5;
                float h=hash(vec2(j,2.))*.36;
                vec2 d=abs(q-vec2(x,h));
                scene+=mix(vec3(.08,.4,.91),vec3(.9,.04,.42),float(j%2))*exp(-70.*d.x-10.*d.y);
            }
        }
    }
    if(theme==4){
        vec2 cell=q*vec2(162.,4.);
        float t=hash(floor(cell));
        vec2 f=fract(cell);
        scene=mix(vec3(.065,.025,.015),vec3(.68,.37,.19),t*t);
        if(f.x<.15 || f.y<.08+t*.17)scene*=.16;
        if(f.y>.92)scene=vec3(.20,.095,.05);
        scene*=.45+.6*pow(abs(sin(q.x*11.)),4.);
        if(abs(fract(q.x*6.+.5)-.5)<.02) scene=vec3(.1,.056,.03);
        if(f.y>.955) scene+=vec3(.36,.15,.04);
        if(t>.6 && f.y>.64 && f.y<.70)scene+=vec3(.27,.18,.1);
        vec2 lamp=vec2(abs(q.x)-.3,q.y-.135);
        float d=length(lamp*vec2(1.9,1.));
        scene+=vec3(.81,.39,.12)*exp(-9.*d);
        if(lamp.y<0. && abs(lamp.x)<.001)scene*=.1;
        if(d<.063 && lamp.y<.003)scene=vec3(.18,.095,.05)+vec3(.4,.23,.12)*pow(d/.063,8.);
        if(d<.032 && lamp.y>=.003)scene=vec3(1.45,1.1,.62);
    }
    if(theme==5){
        vec2 sky=q+vec2(age*.001,0.);
        float stars=step(.996,hash(floor(sky*450.)));
        scene=vec3(.016,.027,.078)+stars*.7+vec3(.08,.08,.18)*exp(-12.*abs(q.y+q.x*.6-.23));
        vec2 p=(q-vec2(.21,.23))*vec2(1.9,1.);
        float r=length(p);
        if(r<.19)scene=vec3(.19,.46,.78)*max(0.,.25-p.x*4.-p.y*2.)*(.81+.15*sin(p.y*113.+sin(p.x*26.+age*.1)));
        scene+=vec3(.12,.37,.68)*exp(-115.*abs(r-.19));
    }
    if(theme==7){
        vec2 brick=q*vec2(9.,14.);
        brick.x+=.5*mod(floor(brick.y),2.);
        vec2 edge=abs(fract(brick)-.5);
        float mortar=smoothstep(.41,.49,max(edge.x,edge.y));
        float grain=noise2(q*vec2(135.,340.));
        scene=vec3(.34,.13,.055)*(.5+.5*hash(floor(brick)))*(.5+.5*grain)*(1.-.72*mortar);
        if(abs(q.x)<.355 && q.y>.024){
            vec2 fire=vec2(q.x*2.8,(.40-q.y)*2.7);
            vec2 f=fire*vec2(7.,2.)-vec2(0.,age*1.7);
            f.x+=noise2(f*.74)*1.4;
            float h=noise2(f)*.64+noise2(f*2.1)*.36+noise2(f*5.1)*.22;
            float flame=1.4*h-fire.y-.45*abs(fire.x)-.15;
            scene=vec3(.055,.016,.009)+vec3(.41,.087,.008)*exp(-abs(flame)*3.);
            scene+=vec3(.89,.29,.022)*smoothstep(.02,.15,flame);
            scene+=vec3(.34,.62,.33)*smoothstep(.18,.53,flame);
            for(int j=0;j<4;j++){
                float signX=mod(float(j),2.)*2.-1.;
                vec2 logPos=vec2(q.x-signX*.13,q.y-.34-.06*float(j/2)+signX*q.x*.22);
                float wood=length(logPos*vec2(4.8,26.));
                if(wood<1.)scene=vec3(.28,.072,.015)*grain+vec3(.7,.23,.03)*pow(wood,7.);
            }
        }
        scene+=vec3(.19,.055,.01)*exp(-7.*abs(q.y-.29));
    }
    if(theme==8)scene=vec3(.006);
    float fade=1.-smoothstep(.61,1.,sampleUV.y);
    fade*=1.-smoothstep(.16,.72,1.-uv.y);
    color=vec4(mix(vec3(.018,.021,.038),scene,.84*fade),1.);
}
"""


def transform(x=0, y=0, z=0, angle=0):
    s, c = math.sin(angle), math.cos(angle)
    return np.array([[c, 0, s, x], [0, 1, 0, y], [-s, 0, c, z], [0, 0, 0, 1]], "f")


def rotate(axis, angle):
    matrix = np.eye(4, dtype="f")
    i, j = (axis+1)%3, (axis+2)%3
    matrix[i,i] = matrix[j,j] = math.cos(angle)
    matrix[j,i] = math.sin(angle)
    matrix[i,j] = -matrix[j,i]
    return matrix


def jacket(ctx, shader, side):
    # Две картонные панели и три сгиба. Открытая кромка обращена к диску.
    vertices = []

    def quad(points, normal):
        uv = [(0,0), (1,0), (1,1), (0,1)]
        for k in (0,1,2,0,2,3):
            vertices.append((*points[k], *normal, *uv[k]))

    corners = [(-1,-1), (1,-1), (1,1), (-1,1)]
    top = [(x*1.56, .024, z*1.56) for x,z in corners]
    bottom = [(x,-y,z) for x,y,z in top]
    quad(top, (0,1,0))
    quad(bottom[::-1], (0,-1,0))
    for k, (x,z) in enumerate(corners):
        a,b = corners[k-1]
        if x == a == -side:
            continue
        quad([top[k-1], top[k], bottom[k], bottom[k-1]], ((x+a)/2,0,(z+b)/2))
    return ctx.vertex_array(shader, [
        (ctx.buffer(np.array(vertices, "f")), "3f 3f 2f", "pos", "normal", "uv")])


def platter_mesh(vertices, indices):
    """Заменяем штифты обода поверхностью для сглаживания, сохраняя шпиндель."""
    spindle = vertices[:, 1] > .9
    triangles = indices.reshape(-1, 3)
    kept = spindle[triangles].all(axis=1)
    center = vertices[spindle]
    ids = np.cumsum(spindle)-1
    # Скос над резиновым основанием диска, размеры в единицах GLB.
    count = 192
    angles = np.arange(count)*math.tau/count
    u, v = np.cos(angles), np.sin(angles)
    rings = [np.column_stack((r*u, np.full_like(u,h), r*v, .844*u,
                              np.full_like(u,.537), .844*v, u*0, v*0))
             for r, h in ((1.616,.746), (1.547,.854))]
    i = np.arange(len(angles))+len(center)
    j = np.roll(i,-1)
    faces = np.column_stack((i,i+count,j,j,i+count,j+count))
    return (np.vstack([center,*rings]).astype("f"),
            np.concatenate((ids[triangles[kept]].ravel(),faces.ravel())).astype("u4"))


class Loader:
    def load_opengl_function(self, name):
        return QOpenGLContext.currentContext().getProcAddress(name.encode()) or 0


class Scene:
    def __init__(self):
        gl.init_context(Loader())
        self.ctx = gl.get_context()
        self.shader = self.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.sky = self.ctx.program(vertex_shader=SKY_VERTEX, fragment_shader=SKY)
        self.triangle = self.ctx.vertex_array(self.sky, [])
        self.backgrounds = []
        for name in ("club.jpg", "rooftop.jpg", "orbit.jpg"):
            tex = self.texture((ASSETS/name).read_bytes())
            tex.repeat_x = tex.repeat_y = False
            self.backgrounds.append(tex)
        self.grooves = [self.ctx.texture((480,1),1,bytes(480)) for _ in range(2)]
        self.waves = [None,None]
        self.covers = [None, None]
        self.images = [None, None]
        self.parts = []
        self.read_model()
        self.jackets = [jacket(self.ctx, self.shader, side) for side in (-1, 1)]

    def texture(self, data, cover=False):
        with Image.open(BytesIO(data)) as image:
            if cover:
                image = ImageOps.fit(image, (768, 768))
            tex = self.ctx.texture(image.size, 3, image.convert("RGB").tobytes())
        tex.build_mipmaps()
        tex.anisotropy = 4
        return tex

    def read_model(self):
        with (ASSETS/"velvynil.glb").open("rb") as f:
            f.seek(12)
            size, _ = struct.unpack("<II", f.read(8))
            g = json.loads(f.read(size))
            f.read(8)
            binary = f.read()

        def view(i):
            v = g["bufferViews"][i]
            offset = v.get("byteOffset", 0)
            return binary[offset:offset+v["byteLength"]]

        def array(i):
            a = g["accessors"][i]
            dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]]
            return np.frombuffer(view(a["bufferView"]), dtype,
                                 offset=a.get("byteOffset", 0)).reshape(a["count"], -1)

        textures = [self.texture(view(img["bufferView"])) for img in g["images"]]
        meshes = {}
        platters = {node["mesh"] for node in g["nodes"]
                    if node["name"] in ("RecordA_Polished nickel","RecordB_Polished nickel")}
        for i, mesh in enumerate(g["meshes"]):
            prim, = mesh["primitives"]
            attr = prim["attributes"]
            pos, normal = array(attr["POSITION"]), array(attr["NORMAL"])
            uv = array(attr["TEXCOORD_0"]) if "TEXCOORD_0" in attr else np.zeros((len(pos), 2))
            vertices = np.hstack((pos, normal, uv)).astype("f")
            indices = array(prim["indices"]).astype("u4")
            if i in platters:
                vertices, indices = platter_mesh(vertices, indices)
            vao = self.ctx.vertex_array(self.shader, [
                (self.ctx.buffer(vertices), "3f 3f 2f", "pos", "normal", "uv")
            ], self.ctx.buffer(indices))
            mat = g["materials"][prim["material"]]
            pbr = mat["pbrMetallicRoughness"]
            tex = None
            if "baseColorTexture" in pbr:
                tex = textures[g["textures"][pbr["baseColorTexture"]["index"]]["source"]]
            meshes[i] = (vao, mat["name"], tex, tuple(pbr.get("baseColorFactor", [1]*4)[:3]),
                         pbr.get("metallicFactor", 1), pbr.get("roughnessFactor", 1))

        def visit(index, root, group, offset):
            node = g["nodes"][index]
            offset = offset + node.get("translation", [0]*3)
            if "mesh" in node:
                self.parts.append((root, group, offset, *meshes[node["mesh"]]))
            for child in node.get("children", []):
                visit(child, root, node["name"], offset)

        for root in g["scenes"][0]["nodes"]:
            visit(root, g["nodes"][root]["name"], "", np.zeros(3))

    def draw(self, fbo, size, vp, eye, mixer, focus, place, records, side_offset=0, pair_aspect=0):
        ctx, shader = self.ctx, self.shader
        ctx.detect_framebuffer(fbo).use()
        ctx.viewport = (0, 0, *size)
        ctx.clear()
        ctx.disable(gl.DEPTH_TEST)
        # На двух экранах масштаб общий, даже если у окон разные пропорции.
        theme = place
        place = (0,1,2,1,0,2,1,0,2)[theme]
        background = self.backgrounds[place]
        time = monotonic()%3600
        self.sky["theme"] = theme
        self.sky["age"] = time
        shader["phaseLight"] = time*.35
        shader["environment"] = 2
        shader["groove"] = 1
        background.use(2)
        background.use()
        aspect = size[0]/size[1]
        width = max(1.9, pair_aspect or aspect)
        scale_y = background.width/background.height/width
        self.sky["scale"] = aspect/width, scale_y
        self.sky["side"] = side_offset
        # Над тонармами оставляем зрителей, крыши и линию атмосферы.
        self.sky["crop"] = max(0., (.66, .50, .33)[place] - (.20, .14, .15)[place]*scale_y)
        self.triangle.render(vertices=3)
        ctx.enable(gl.DEPTH_TEST)
        shader["vp"].write(vp.T.astype("f").tobytes())
        shader["eye"] = tuple(eye)
        shader["leftLight"] = [(.29,.42,1), (.4,.55,1), (.21,.65,1)][place]
        shader["rightLight"] = [(1,.20,.54), (1,.55,.23), (.38,.85,1)][place]
        if theme>=3:
            tint = [(.88,.5,.20),(.94,.44,.21),(.25,.58,.99),(.95,.11,.5),(1.,.31,.08),(.65,.7,.78)][theme-3]
            shader["leftLight"] = tuple(k*(1+.12*math.sin(time*.6)) for k in tint)
            shader["rightLight"] = tint[::-1] if theme in (3,5,6) else tint
        motion = {"Cross": ((mixer.cross-.5)*1.1, 0, 0)}
        leds = {}
        for i, d in enumerate(mixer.decks):
            tag = "AB"[i]
            peaks = d.audio.peaks if d.audio else None
            if self.waves[i] is not peaks:
                self.waves[i] = peaks
                self.grooves[i].write(np.clip(peaks*255,0,255).astype("u1").tobytes() if peaks is not None else bytes(480))
            record = records[i]
            axis, side = (-3.85, 2.89)[i], 2*i-1
            shader["shadow"+tag] = (
                axis+side*record.shift, record.height,
                axis+side*record.sleeve if record.sleeve is not None else 100.,
                0. if record.empty else .44*min(1., record.height*6))
            data = record.cover
            if self.images[i] is not data:
                self.images[i] = data
                if self.covers[i]:
                    self.covers[i].release()
                self.covers[i] = None
                if data:
                    try:
                        self.covers[i] = self.texture(data, True)
                    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                        pass
            radius = 144-84*record.fraction
            dist = math.hypot(196, 92)
            angle = math.atan2(-92,-196)+math.acos((dist**2+230**2-radius**2)/(460*dist))
            motion["Record"+tag] = (0, 0, -math.tau*record.spin/1.8)
            motion["Arm"+tag] = (0, 0, angle+(PARK-angle)*record.park)
            motion["Pitch"+tag] = (0, (d.speed-1)*8, 0)
            motion["Level"+tag] = (0, (.5-d.level)*.53, 0)
            for k, v in enumerate(d.knobs):
                motion[f"Dial{tag}{k}"] = (0, 0, -2.36*v)
            for j in range(15):
                lit = (1,.04,.01) if j < 2 else (1,.45,.04) if j < 5 else (.08,1,.52)
                leds[f"VU{tag}{j}"] = lit if d.meter > 1.1*.78**j else (.007,.008,.01)
        for root, group, offset, vao, name, tex, base, metal, rough in self.parts:
            if focus is not None and root != "Deck"+"AB"[focus]:
                continue
            x, y, z = offset
            dx, dz, angle = motion.get(group, (0, 0, 0))
            channel = int(root=="DeckB")
            shader["rpmMode"] = float(mixer.decks[channel].rpm>1)
            if name=="Vinyl":
                self.grooves[channel].use(1)
            if group in ("RecordA","RecordB") and name=="Polished nickel" and records[channel].platter is not None:
                angle = -math.tau*records[channel].platter/1.8
            model = transform(x+dx, y, z+dz, angle)
            vinyl = group in ("RecordA","RecordB") and name != "Polished nickel"
            shader["recordPart"] = vinyl
            if vinyl:
                i = int(group=="RecordB")
                r = records[i]
                if r.empty:
                    continue
                side = 2*i-1
                center = transform(x+side*r.shift, y+.9+r.height, z) @ rotate(0, r.tilt)
                model = center @ transform(y=-.9, angle=angle)
                if name in ("PaperA", "PaperB"):
                    tex = self.covers[i] or tex
                    if r.sleeve is not None:
                        sleeve = center @ transform(x=side*(r.sleeve-r.shift))
                        shader["model"].write(sleeve.T.tobytes())
                        shader["recordPart"] = False
                        shader["kind"] = 4
                        shader["base"] = (1.,1.,1.)
                        shader["metal"], shader["rough"] = .03, .62
                        tex.use()
                        self.jackets[i].render()
                        shader["recordPart"] = True
            elif group in ("ArmA","ArmB"):
                lift = records[int(group=="ArmB")].lift
                model = model @ transform(y=1.21) @ rotate(2, lift) @ transform(y=-1.21)
            shader["model"].write(model.T.tobytes())
            if tex:
                tex.use()
            if group in ("RecordA","RecordB") and name == "Polished nickel":
                shader["kind"] = 3
                # Из 152 шагов оставляем 24 за оборот. При 30 кадрах/с
                # даже с питчем +8 % сдвиг меньше половины шага за кадр.
                shader["rimOffset"] = (128*angle/math.tau) % 1.
            else:
                shader["kind"] = -1 if group in leds or name in ("Amber","Signal","Strobe") else (
                    2 if name == "Vinyl" else int(tex is not None))
            shader["base"] = leds.get(group, base)
            shader["metal"], shader["rough"] = metal, rough
            vao.render()
