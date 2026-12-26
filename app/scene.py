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
# Название, текстура, высота центра видимой полосы, свет слева и справа.
ROOMS = (
    ("Комната меломана", "collector", .34, (1.,.52,.19), (.32,.49,.89)),
    ("Дождь за окном", "rain", .52, (.18,.46,1.), (.98,.54,.28)),
    ("Японский джаз-бар", "kissa", .43, (1.,.38,.12), (.82,.29,.10)),
    ("Ламповая студия", "studio", .51, (1.,.64,.25), (1.,.43,.21)),
    ("Зал Hi-Fi", "hifi", .48, (1.,.89,.71), (.76,.69,.56)),
    ("Ночной клуб", "club", .455, (.045,.66,1.), (1.,.055,.62)),
    ("Советская квартира", "ussr", .395, (1.,.49,.155), (.28,.54,.95)),
    ("Советский гараж", "garage", .55, (.22,.58,.91), (1.,.42,.105)),
    ("Советская детская", "kids", .408, (1.,.87,.55), (.86,.55,.29)),
    ("Чёрный фон", "black", 0., (.46,)*3, (.34,)*3),
    ("На Луне", "moon", .135, (0.65, 0.75, 1), (0.4, 0.55, 0.85)),
    ("На Марсе", "mars", .22, (1, 0.38, 0.14), (1, 0.74, 0.52)),
    ("На заводе виниловых пластинок", "press", 0.35, (1, 0.55, 0.25), (0.35, 0.65, 0.83)),
    ("Среди снежных гор", "snow", .21, (1, 0.66, 0.64), (0.45, 0.7, 1)),
    ("На пляже", "beach", .09, (1, 0.8, 0.45), (0.25, 0.83, 1)),
    ("В спортзале", "gym", 0.32, (1, 0.22, 0.18), (0.65, 0.73, 1)),
    ("В Сибири", "taiga", .16, (0.55, 0.79, 1), (1, 0.73, 0.34)),
    ("Советская новогодняя открытка", "card", .12, (1, 0.39, 0.22), (0.43, 0.73, 1)),
    ("Тропический вид", "island", 0.32, (0.38, 1, 0.68), (0.24, 0.76, 1)),
)
ROOM_CLOCK = monotonic()

# Один и тот же свет для фона и отражений на материалах.
ROOM_LIGHT = """
uniform int room;
uniform vec2 lamps;
uniform float phase;
float hash(vec2 p){return fract(sin(dot(p,vec2(74.5,123.7)))*25345.34);}
vec3 illuminate(vec3 rgb, vec2 st){
    float side=smoothstep(.25,.75,st.x);
    float gain=mix(lamps.x,lamps.y,side);
    if(room==4 || room==12 || room==15){
        // Мягкая движущаяся тень от окна.
        float line=st.x-.48*st.y+.13*sin(phase*.19);
        gain*=.78+.22*smoothstep(-.2,.12,sin(line*14.));
    }
    if(room==3){
        float tubes=1.-smoothstep(.10,.19,min(st.x,1.-st.x));
        gain+=tubes*.14*sin(phase*1.35+st.x*16.);
    }
    if(room==5){
        // Прожекторы на балконе. Та же проекция попадает в отражения.
        vec2 travel=vec2(st.x-.135,.854-st.x);
        vec2 slope=vec2(1.12,.94)+.46*sin(phase*vec2(.52,.41)+vec2(0.,1.7));
        vec2 dist=abs(st.y-vec2(.246,.279)-travel*slope);
        vec2 spread=.012+.16*max(travel,vec2(0.));
        vec2 beams=exp(-dist/spread)*smoothstep(vec2(0.),vec2(.045),travel)
                    *(1.-smoothstep(vec2(.29),vec2(.62),travel));
        rgb+=vec3(.02,.53,.78)*beams.x+vec3(.76,.025,.44)*beams.y;
        vec2 ball=(st-vec2(.329,.467))*vec2(3.,1.);
        float glitter=pow(max(0.,cos(74.*ball.x+phase*2.)*cos(83.*ball.y)),12.);
        rgb+=vec3(.55,.68,.86)*glitter*(1.-smoothstep(.16,.19,length(ball)));
    }
    if(room==6){
        // Закруглённый экран кинескопа на панораме и в отражениях.
        vec2 tv=abs((st-vec2(.771,.455))/vec2(.043,.103));
        float screen=1.-smoothstep(.87,1.,length(pow(tv,vec2(5.))));
        float sweep=fract(st.y*4.7-phase*.29)-.5;
        float glow=exp(-sweep*sweep*62.);
        rgb+=vec3(.075,.12,.17)*screen*(glow+.38*sin(phase*2.1));
    }
    if(room==7){
        // Тёплый ореол у верстака, в том числе на отражающих поверхностях.
        vec2 delta=(st-vec2(.858,.198))*vec2(3.,1.);
        rgb+=vec3(.21,.105,.022)*exp(-8.*dot(delta,delta))*lamps.y;
    }
    if(room==8 || room==16 || room==18){
        // Тени от листвы за окном медленно смещаются по комнате.
        vec2 leaf=st*vec2(46.,15.)+vec2(.54*sin(.86*phase),.31*cos(.62*phase));
        float shade=sin(leaf.x+1.6*sin(leaf.y))+cos(leaf.y*1.7+.7*sin(leaf.x));
        gain*=1.-.19*smoothstep(-.3,1.55,shade);
    }
    if(room==10){
        vec2 star=st*vec2(180.,60.);
        float seed=hash(floor(star));
        float glint=.55+.42*sin(phase*1.7+seed*81.);
        rgb+=vec3(.78,.87,1.)*glint*step(.89,seed)*(1.-smoothstep(.02,.14,length(fract(star)-.5)))
               *(1.-smoothstep(.16,.31,st.y));
    }
    if(room==11 || room==13){
        // Свет над гребнями гор и марсианская дымка.
        float haze=sin(st.x*11.+st.y*3.+phase*.24);
        gain*=.95+.05*haze;
    }
    if(room==14){
        // Блики на воде за линией прибоя.
        float sea=smoothstep(.14,.19,st.y)*(1.-smoothstep(.19,.32,st.y))
                 *smoothstep(.26,.52,st.x);
        float wave=sin(380.*st.y+phase*1.9+sin(st.x*86.+phase));
        rgb+=vec3(.08,.12,.14)*sea*smoothstep(.84,1.,wave);
    }
    if(room==17){
        vec2 delta=(st-vec2(.79,.075))*vec2(3.,1.);
        rgb+=vec3(.22,.12,.035)*exp(-42.*dot(delta,delta))*(1.+.5*sin(phase*1.6));
    }
    return rgb*gain;
}
"""

FRAGMENT = """
#version 330
in vec3 p,n,radial,localPos;
uniform float rimOffset;
uniform sampler2D groove;
uniform float rpmMode;
uniform bool recordPart, matte;
uniform vec4 shadowA, shadowB;
in vec2 tex;
uniform vec3 eye, base, leftLight, rightLight;
uniform float metal, rough;
uniform int kind;
uniform sampler2D surface, roomMap;
""" + ROOM_LIGHT + """
out vec4 color;
vec3 light(vec3 N, vec3 V, vec3 L, vec3 tint, vec3 c){
    L=normalize(L);
    float shine=matte ? 0. : pow(max(dot(N,normalize(V+L)),0.),mix(110.,5.,rough));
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
    if(!matte) a+=metal*(.06+c)*pow(abs(r.y),8.);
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
        if(matte) a*=grooves;
        else a=.54*a+vec3(.26,.31,.41)*flare*(.12+c.r*16.)*grooves;
    }
    if(!matte && (kind==2 || ((kind==0 || kind==1) && !recordPart))){
        // Проекция отражённого луча на стену позади установки.
        vec3 hit=p+r*clamp((p.z+6.)/max(.05,-r.z),0.,26.);
        vec2 st=vec2(.5+hit.x/30.,.89-hit.y/12.);
        float weight=smoothstep(-.12,.38,-r.z);
        float lod=kind==2 ? 3.2 : 4.+rough*2.;
        vec3 glow=illuminate(textureLod(roomMap,st,lod).rgb,st);
        float fresnel=pow(1.-clamp(dot(N,V),0.,1.),3.);
        float strength=kind==2 ? .115 : .038+.06*metal;
        a+=glow*glow*weight*(strength+.11*fresnel);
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
""" + ROOM_LIGHT + """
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
    if(room==1){
        // Независимые дорожки капель на стекле.
        for(int layer=0;layer<2;layer++){
            vec2 grid=sampleUV*vec2(183.,8.)*(1.+float(layer)*.56);
            float seed=hash(vec2(floor(grid.x),float(layer)));
            grid.y-=phase*(.32+seed*1.25)+seed*53.;
            vec2 drop=fract(grid)-.5;
            drop.x+=.21*sin(seed*24.+phase*.65);
            drop.y*=4.;
            float wet=(1.-smoothstep(.04,.28,length(drop)))*step(.38,seed);
            scene=mix(scene,texture(panorama,sampleUV+drop*.036).rgb+.17,wet);
            scene+=.075*(1.-smoothstep(.0,.09,abs(drop.x)))*step(.38,seed)
                   *smoothstep(-1.8,-.18,drop.y)*(1.-smoothstep(-.1,.13,drop.y));
        }
    }
    if(room==2){
        float haze=noise2(sampleUV*vec2(9.,4.)+vec2(phase*.095,phase*.05));
        scene+=vec3(.12,.083,.049)*haze*haze;
    }
    if(room==0 || room==3 || (room>=6 && room!=10)){
        vec2 dust=sampleUV*vec2(82.,19.)+vec2(.15*sin(phase*.32),phase*.23);
        float seed=hash(floor(dust));
        vec2 mote=fract(dust)-.5+.23*sin(vec2(phase*.6,phase*.28)+seed*73.);
        scene+=vec3(.44,.31,.16)*step(.93,seed)*(1.-smoothstep(.01,.085,length(mote)));
    }
    scene=illuminate(scene,sampleUV);
    float shade=(1.-smoothstep(.68,1.,sampleUV.y))*(1.-smoothstep(.21,.72,q.y));
    color=vec4(mix(vec3(.024,.021,.023),scene,.87*shade),1.);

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
        self.rooms = {}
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

    def draw_room(self, room, name, horizon, size, side_offset, pair_aspect):
        shader = self.shader
        if room not in self.rooms:
            tex = self.texture((ASSETS/f"room-{name}.png").read_bytes())
            tex.repeat_x = tex.repeat_y = False
            self.rooms[room] = tex
        background = self.rooms[room]
        phase = monotonic()-ROOM_CLOCK
        lamps = (1+.15*math.sin(.39*phase+room)+.045*math.sin(.83*phase),
                 1+.16*math.sin(.31*phase+1.7)+.04*math.sin(.72*phase))
        if name == "ussr":
            # Голубой отсвет меняется вместе с яркостью телевизора.
            lamps = lamps[0], 1+.14*math.sin(phase*2.1)+.08*math.sin(phase*.77)
        elif name == "garage":
            lamps = .96+.12*math.sin(phase*.45), 1+.11*math.sin(phase*.72)+.035*math.sin(phase*3.2)
        for program in (shader, self.sky):
            program["lamps"] = lamps
            program["phase"] = phase
        background.use(2)
        shader["roomMap"] = 2
        shader["room"] = self.sky["room"] = room
        background.use()
        aspect = size[0]/size[1]
        width = max(1.9, pair_aspect or aspect)
        scale_y = background.width/background.height/width
        self.sky["scale"] = aspect/width, scale_y
        self.sky["side"] = side_offset
        self.sky["crop"] = max(0., horizon-.14*scale_y)
        self.triangle.render(vertices=3)
        return lamps

    def draw(self, fbo, size, vp, eye, mixer, focus, place, records, side_offset=0, pair_aspect=0):
        ctx, shader = self.ctx, self.shader
        ctx.detect_framebuffer(fbo).use()
        ctx.viewport = (0, 0, *size)
        ctx.clear(alpha=1.)
        ctx.disable(gl.DEPTH_TEST)
        _, name, horizon, left, right = ROOMS[place]
        matte = name == "black"
        shader["matte"] = matte
        shader["groove"] = 1
        lamps = (1., 1.) if matte else self.draw_room(place, name, horizon, size, side_offset, pair_aspect)
        ctx.enable(gl.DEPTH_TEST)
        shader["vp"].write(vp.T.astype("f").tobytes())
        shader["eye"] = tuple(eye)
        shader["leftLight"] = tuple(k*lamps[0] for k in left)
        shader["rightLight"] = tuple(k*lamps[1] for k in right)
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
