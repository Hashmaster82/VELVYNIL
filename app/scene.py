"""Отрисовка экспорта studio/build.py в контексте OpenGL окна Qt."""
import json
import math
import struct
from io import BytesIO

import moderngl as gl
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from PySide6.QtGui import QOpenGLContext

from .music import ASSETS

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
uniform float rimSpeed;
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
    vec3 N=normalize(n), V=normalize(eye-p);
    vec3 c=base;
    if(kind>0)c*=pow(texture(surface,tex).rgb,vec3(2.2));
    vec3 a=c*(.24+.14*N.y);
    a+=light(N,V,vec3(2,6,3),vec3(1,.96,.91),c);
    a+=light(N,V,vec3(-6,4,-4),leftLight*1.6,c);
    a+=light(N,V,vec3(6,3,-3),rightLight*1.4,c);
    vec3 r=reflect(-V,N);
    a+=metal*(.06+c)*pow(abs(r.y),8.);
    if(kind==3 && localPos.y<.9){
        // Четыре ряда по 152 метки из studio/build.py.
        float row=(localPos.y-.765)/.0237;
        float k=clamp(round(row),0.,3.);
        float y=abs(row-k);
        float phase=atan(localPos.x,localPos.z)/6.2831853;
        float x=fract(phase*152.+k*.5+.5)-.5;
        float radius=k==1. ? .48 : .32;
        float d=length(vec2(x*2.35,y));
        float aa=clamp(fwidth(d)*.5,.025,.35);
        float dotMask=1.-smoothstep(radius-aa,radius+aa,d);
        // При 50 кадрах/с выше 0.296 скорости метки уже меняют видимое
        // направление. Усредняем их по окружности до этого порога.
        float band=.85*sqrt(max(radius*radius-y*y,0.));
        float mask=mix(dotMask,band,smoothstep(.10,.28,abs(rimSpeed)));
        float mark=1.-smoothstep(.0015,.0025,abs(phase));
        a=mix(vec3(.012),vec3(.58,.57,.62)+a*.45,mask);
        a=mix(a,vec3(1.,.48,.12),mark);
    }
    if(kind==2){
        float flare=pow(1.-abs(dot(V,normalize(radial))),7.);
        float ring=length(radial)*630.;
        float grooves=.78+.22*sin(ring)*(1.-smoothstep(1.,3.,fwidth(ring)));
        a=.54*a+vec3(.26,.31,.41)*flare*(.12+c.r*16.)*grooves;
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
uniform int place;
uniform float aspect;
out vec4 color;
float hash(vec2 x){return fract(sin(dot(x,vec2(41.31,289.1)))*4375.54);}
void main(){
    vec2 p=(uv-.5)*vec2(aspect,1);
    vec3 c=vec3(.024,.027,.056);
    if(place==0){
        c+=vec3(.17,.09,.28)*smoothstep(-.3,.6,p.y);
        for(int i=-6;i<=6;i++){
            float x=float(i)*.48;
            float d=abs(p.x-x+sin(x*7.)*p.y*.6);
            vec3 tint=mix(vec3(.16,.55,1),vec3(1,.16,.39),sin(x*5.)*.5+.5);
            c+=tint*(.09*exp(-d*8.)+.4*exp(-d*75.))*smoothstep(-.05,.52,p.y);
        }
        float crowd=.135+hash(vec2(floor(p.x*7.),1))*.06;
        crowd+=.08*sqrt(max(0.,1.-pow(abs(fract(p.x*7.)-.5)*2.,2.)));
        c*=.24+.76*smoothstep(crowd-.03,crowd+.04,p.y);
    }else if(place==1){
        c+=vec3(.22,.2,.46)*uv.y+vec3(.65,.25,.07)*exp(-abs(p.y-.22)*9.);
        vec2 grid=p*vec2(8.,1.);
        if(p.y<hash(vec2(floor(grid.x),2))*.32+.06){
            vec2 s=p*vec2(64.,46.);
            float w=step(.73,hash(floor(s)))*step(.52,fract(s.x))*step(.56,fract(s.y));
            c=vec3(.042,.056,.12)+vec3(.87,.58,.26)*w;
        }
    }else{
        float horizon=p.y+.064*p.x*p.x-.23;
        c+=step(.997,hash(floor(p*360.)))*.8;
        if(horizon<0.)c=vec3(.025,.14,.31)+vec3(.1,.18,.22)*hash(floor(p*36.));
        c+=vec3(.24,.68,1.)*exp(-abs(horizon)*26.);
        float rib=abs(fract((p.x*(1.-.3*p.y)+.8)/1.6)-.5);
        if(rib>.46)c=vec3(.08,.12,.16)+vec3(.21,.62,.84)*exp(-abs(rib-.47)*390.);
    }
    color=vec4(c*smoothstep(-.68,.23,p.y),1);
}
"""


def transform(x=0, y=0, z=0, angle=0):
    s, c = math.sin(angle), math.cos(angle)
    return np.array([[c, 0, s, x], [0, 1, 0, y], [-s, 0, c, z], [0, 0, 0, 1]], "f")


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
        self.covers = [None, None]
        self.images = [None, None]
        self.parts = []
        self.read_model()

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

    def draw(self, fbo, size, vp, eye, mixer, focus, place):
        ctx, shader = self.ctx, self.shader
        ctx.detect_framebuffer(fbo).use()
        ctx.viewport = (0, 0, *size)
        ctx.clear()
        ctx.disable(gl.DEPTH_TEST)
        self.sky["place"] = place
        self.sky["aspect"] = size[0]/size[1]
        self.triangle.render(vertices=3)
        ctx.enable(gl.DEPTH_TEST)
        shader["vp"].write(vp.T.astype("f").tobytes())
        shader["eye"] = tuple(eye)
        shader["leftLight"] = [(.62,.35,1), (.4,.55,1), (.21,.65,1)][place]
        shader["rightLight"] = [(1,.26,.36), (1,.55,.23), (.38,.85,1)][place]
        motion = {"Cross": ((mixer.cross-.5)*1.1, 0, 0)}
        leds = {}
        for i, d in enumerate(mixer.decks):
            tag = "AB"[i]
            data = d.audio.cover if d.audio else None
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
            radius = 144-84*d.pos/(d.duration or 1)
            dist = math.hypot(196, 92)
            angle = math.atan2(-92,-196)+math.acos((dist**2+230**2-radius**2)/(460*dist))
            motion["Record"+tag] = (0, 0, -math.tau*d.pos/1.8)
            motion["Arm"+tag] = (0, 0, angle)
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
            shader["model"].write(transform(x+dx, y, z+dz, angle).T.tobytes())
            if name in ("PaperA", "PaperB"):
                tex = self.covers[int(name=="PaperB")] or tex
            if tex:
                tex.use()
            if group in ("RecordA","RecordB") and name == "Polished nickel":
                shader["kind"] = 3
                shader["rimSpeed"] = float(mixer.decks[int(group=="RecordB")].v)
            else:
                shader["kind"] = -1 if group in leds or name in ("Amber","Signal","Strobe") else (
                    2 if name == "Vinyl" else int(tex is not None))
            shader["base"] = leds.get(group, base)
            shader["metal"], shader["rough"] = metal, rough
            vao.render()
