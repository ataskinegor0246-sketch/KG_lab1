import numpy as np
from math import floor
from PIL import Image, ImageTk
from numba import njit
import tkinter as tk
import random
from pathlib import Path

@njit(cache=True)
def baricentcricCoord(x:np.uint8,y:np.uint8,
                      x0:np.float64, y0:np.float64,
                      x1:np.float64, y1:np.float64,
                      x2:np.float64, y2:np.float64
                      )-> np.array:
    """Считает барометрические координаты относительно 3 координат"""
    denominator = ((x0-x2)*(y1-y2))-((x1-x2)*(y0-y2))
    if denominator == 0 : return np.array([-1.0,-1.0,1.0])

    lambda0 = (((x-x2)*(y1-y2))-((x1-x2)*(y-y2)))/denominator
    lambda1 = (((x0-x2)*(y-y2))-((x-x2)*(y0-y2)))/denominator
    lambda2 = 1.0 - lambda0 - lambda1

    return np.array((lambda0, lambda1, lambda2))

@njit(cache=True)
def cross(vec1: np.ndarray, 
          vec2:np.ndarray
          ) -> np.array:
    vec = [vec1[1]*vec2[2]-vec1[2]*vec2[1],
           -(vec1[0]*vec2[2]-vec1[2]*vec2[0]),
           vec1[0]*vec2[1]-vec1[1]*vec2[0]]
    return np.array(vec)

@njit(cache=True)
def dot(vec1: np.ndarray, 
        vec2:np.ndarray
        ) -> np.float64:
    return vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2] 

@njit(cache=True)
def norm(vec: np.ndarray) -> np.float64:
    return  np.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
    

@njit(cache=True)
def draw_line(x0:np.uint8, y0:np.uint8, 
              x1:np.uint8, y1:np.uint8, 
              image: np.ndarray
              ) -> int:
    L = max(abs(floor(x0) - floor(x1)), abs(floor(y0) - floor(y1))) + 1
    if L == 1:
        image[y0, x0] = 0
    else:
        x,y = x0,y0
        for _ in range(L):
            image[floor(y),floor(x)] = [0,255,0]
            x += ((x1-x0)/L)
            y += ((y1-y0)/L)
    return 0

@njit(cache=True)
def normalise(vertex:np.ndarray, faces: np.ndarray, vertexNum:int) -> np.ndarray:
    normals = np.zeros((vertexNum, 3), dtype=np.float64)
    
    for face in faces:
        x0 = vertex[face[0]-1][0]
        y0 = vertex[face[0]-1][1]
        z0 = vertex[face[0]-1][2]

        x1 = vertex[face[1]-1][0]
        y1 = vertex[face[1]-1][1]
        z1 = vertex[face[1]-1][2]

        x2 = vertex[face[2]-1][0]
        y2 = vertex[face[2]-1][1]
        z2 = vertex[face[2]-1][2]
        
        norma = normal(x0,y0,z0,
                      x1,y1,z1,
                      x2,y2,z2)
        
        normals[face[0]-1] += norma
        normals[face[1]-1] += norma
        normals[face[2]-1] += norma
        
    for nor in normals:
        nor /= norm(nor)
        
    return normals
    
@njit(cache=True)
def normal(x0:np.float64, y0:np.float64,z0:np.float64,
           x1:np.float64, y1:np.float64,z1:np.float64,
           x2:np.float64, y2:np.float64,z2:np.float64
           )-> np.ndarray:
    vec1 = np.array([x1-x2,y1-y2,z1-z2])
    vec2 = np.array([x1-x0,y1-y0,z1-z0])
    return cross(vec1, vec2)

@njit(cache=True)
def cosin(normal: np.ndarray, light: np.ndarray)-> np.float64:
    return dot(normal, light)/(norm(normal)*norm(light))

@njit(cache=True)
def drawTriangle(image: np.ndarray, 
                x0:np.float64, y0:np.float64,z0:np.float64,
                x1:np.float64, y1:np.float64,z1:np.float64,
                x2:np.float64, y2:np.float64,z2:np.float64, 
                n0: np.ndarray, n1: np.ndarray, n2: np.ndarray,
                light: np.ndarray,
                u0: np.float64, v0: np.float64,
                u1: np.float64, v1: np.float64,
                u2: np.float64, v2: np.float64,
                ZBuffer: np.ndarray,
                Texture: np.ndarray
                ) -> int:
    MaxHeight = image.shape[0]
    MaxWidth = image.shape[1]
    xmin = floor(min(x0,min(x1,x2))) if min(x0,min(x1,x2)) > 0 else 0
    xmax = floor(max(x0,max(x1,x2))) if max(x0,max(x1,x2)) <= MaxWidth else MaxWidth

    ymin = floor(min(y0,min(y1,y2))) if min(y0,min(y1,y2)) > 0 else 0
    ymax = floor(max(y0,max(y1,y2))) if max(y0,max(y1,y2)) <= MaxHeight else MaxHeight

    for i in range(xmin, xmax):
        for j in range(ymin, ymax):
            lambds = baricentcricCoord(i+0.5,j+0.5,x0,y0,x1,y1,x2,y2)
            
            if(lambds[0]>=0 and lambds[1]>=0 and lambds[2]>=0):
                intensity = GuroShadow(lambds,light, n0,n1,n2)


                Z=lambds[0]*z0 + lambds[1]*z1 + lambds[2]*z2
                
                if Z < ZBuffer[j ,i]:
                    
                    tx, ty = getColourCords(Texture.shape[1], Texture.shape[0],
                                                lambds,
                                                u0, v0, u1, v1, u2, v2)
                    
             

                    color = Texture[ty, tx]
                    
                    if intensity < 0: intensity = 0
                    if intensity > 255: intensity = 255
                    
                    image[j,i] = (color*(intensity/255.0))
                    ZBuffer[j ,i] = Z
    return 0


@njit(cache=True)
def renderScenePerspective(
                vertex: np.ndarray, 
                faces: np.ndarray,
                normals: np.ndarray,
                light: np.ndarray,
                textureMap: np.ndarray,
                texture: np.ndarray,
                textNum: np.ndarray,
                scaleX: int, scaleY: int, 
                ZBuffer: np.ndarray,
                ingMat: np.ndarray,
                ) -> int:
    width = ingMat.shape[1]/2
    height = ingMat.shape[0]/2

    for i in range(len(faces)):
        face = faces[i]
        x0 = vertex[face[0]-1][0]
        y0 = vertex[face[0]-1][1]
        z0 = vertex[face[0]-1][2]

        x1 = vertex[face[1]-1][0]
        y1 = vertex[face[1]-1][1]
        z1 = vertex[face[1]-1][2]

        x2 = vertex[face[2]-1][0]
        y2 = vertex[face[2]-1][1]
        z2 = vertex[face[2]-1][2]

        textur = textNum[i]

        u0 = textureMap[textur[0]-1][0] 
        v0 = textureMap[textur[0]-1][1]

        u1 = textureMap[textur[1]-1][0]
        v1 = textureMap[textur[1]-1][1]

        u2 = textureMap[textur[2]-1][0]
        v2 = textureMap[textur[2]-1][1]
                
        
        n0 = normals[face[0]-1]
        n1 = normals[face[1]-1]
        n2 = normals[face[2]-1]


        px0 = floor(x0*scaleX/z0 + width)
        py0 = floor(-y0*scaleY/z0 + height)

        px1 = floor(x1*scaleX/z1 + width)
        py1 = floor(-y1*scaleY/z1 + height)

        px2 = floor(x2*scaleX/z2 + width)
        py2 = floor(-y2*scaleY/z2 + height)

        cos = cosin(normal(x0,y0,z0, 
                           x1,y1,z1, 
                           x2,y2,z2,),
                    light)
        
        if(cos < 0):
            drawTriangle(ingMat,
                        px0,py0,z0,
                        px1,py1,z1,
                        px2,py2,z2,
                        n0, n1, n2,
                        light,
                        u0, v0, 
                        u1, v1,
                        u2, v2,
                        ZBuffer,
                        texture
                )
    return 0

@njit(cache=True)
def renderSceneParallel(
                vertex: np.ndarray, 
                faces: np.ndarray,
                normals: np.ndarray,
                light: np.ndarray,
                texture: np.ndarray,
                textureMap: np.ndarray,
                textNum: np.ndarray,
                scale: int,
                invertY: int,  
                ZBuffer: np.ndarray,
                ingMat: np.ndarray,
                ) -> int:
    width = ingMat.shape[1]/2
    height = ingMat.shape[0]/2

    for i in range(len(faces)):
        face = faces[i]
        
        x0 = vertex[face[0]-1][0]
        y0 = vertex[face[0]-1][1]
        z0 = vertex[face[0]-1][2]

        x1 = vertex[face[1]-1][0]
        y1 = vertex[face[1]-1][1]
        z1 = vertex[face[1]-1][2]

        x2 = vertex[face[2]-1][0]
        y2 = vertex[face[2]-1][1]
        z2 = vertex[face[2]-1][2]

        textur = textNum[i]

        u0 = textureMap[textur[0]-1][0] 
        v0 = textureMap[textur[0]-1][1]

        u1 = textureMap[textur[1]-1][0]
        v1 = textureMap[textur[1]-1][1]

        u2 = textureMap[textur[2]-1][0]
        v2 = textureMap[textur[2]-1][1]
                
        
        n0 = normals[face[0]-1]
        n1 = normals[face[1]-1]
        n2 = normals[face[2]-1]

        px0 = floor(x0*scale + width)
        py0 = floor(invertY*y0*scale + height) 

        px1 = floor(x1*scale + width)
        py1 = floor(invertY*y1*scale + height)

        px2 = floor(x2*scale + width)
        py2 = floor(invertY*y2*scale + height)

        cos = cosin(normal(x0,y0,z0, 
                           x1,y1,z1, 
                           x2,y2,z2,),
                    light)
        
        if(cos < 0):
            drawTriangle(ingMat,
                        px0,py0,z0,
                        px1,py1,z1,
                        px2,py2,z2,
                        n0, n1, n2,
                        light,
                        u0, v0, 
                        u1, v1,
                        u2, v2,
                        ZBuffer,
                        texture)
    return 0


def rotate(x:np.float64,
             y:np.float64,
             z:np.float64,
             shiftX:np.float64,
             shiftY:np.float64,
             shiftZ:np.float64,
             alpha:np.float64,
             betta:np.float64,
             gamma:np.float64
             ) -> np.ndarray:
    RX = np.array(
        [[1,0,0],
         [0, np.cos(alpha), np.sin(alpha)],
         [0, -np.sin(alpha), np.cos(alpha)]]
    )
    RY = np.array(
            [[np.cos(betta),0, np.sin(betta)],
             [0, 1, 0],
             [-np.sin(betta),0 ,np.cos(betta)]]
    )
    RZ = np.array(
            [[np.cos(gamma), np.sin(gamma),0],
             [-np.sin(gamma), np.cos(gamma),0],
             [0,0,1]]
    )    
    R = RX @ RY @ RZ
    return R @ np.array([x,y,z]) + np.array([shiftX,shiftY,shiftZ])
    
@njit(cache=True)
def GuroShadow(
            lambdas: np.ndarray,
            light: np.ndarray,
            n0: np.ndarray, n1: np.ndarray, n2: np.ndarray) -> np.float64:
    I0 = cosin(n0, light)
    I1 = cosin(n1, light)
    I2 = cosin(n2, light) 
    
    return -255 * (lambdas[0]*I0 + lambdas[1]*I1 + lambdas[2]*I2)

@njit(cache=True)
def getColourCords(
            width: np.int32, hight: np.int32,
            lambdas: np.ndarray,
            u0: np.float64, v0: np.float64,
            u1: np.float64, v1: np.float64,
            u2: np.float64, v2: np.float64
            ) -> tuple:
    x = width*(lambdas[0]*u0 + lambdas[1]*u1 + lambdas[2]*u2)
    y = hight*(1-(lambdas[0]*v0 + lambdas[1]*v1 + lambdas[2]*v2))
    return (int(np.floor(x)),int(np.floor(y)))

class Scene:
    def __init__(self, fileName: str, textureFileName: str):
        file = open(fileName)

        vertex = []
        faces = []
        textureMap = []
        textNum = []
        
        for s in file:
            sd = s.split()
            if len(sd) == 0:
                continue
            if sd[0] == 'v':
                vertex.append([float(x) for x in sd[1:]])
            elif sd[0] == 'f':
                faces.append([int(x.split('/')[0]) for x in sd[1:]])
                textNum.append([int(x.split('/')[1]) for x in sd[1:]])
            elif sd[0] == 'vt':
                textureMap.append([float(x.split('/')[0]) for x in sd[1:]])
    
        file.close()
        
        num = len(vertex)
        
        self.vertex = np.array(vertex)
        self.faces = np.array(faces)
        self.normals = normalise(self.vertex, self.faces, num)
        self.textureMap = np.array(textureMap)
        self.textNum = np.array(textNum)
        self.texture =  np.array(Image.open(textureFileName)) 
        
        self.light = np.array([0.5,1,1])


class Renderer:
    def __init__(self, W, H, scaleX, scaleY):
        self.H = H
        self.W = W

        self.shiftX = 0
        self.shiftY = 0
        self.shiftZ = 1

        self.scaleX = scaleX
        self.scaleY = scaleY
        self.invertY = -1

        self.alpha = 0
        self.betta = 0
        self.gamma = 0

        self.perspectiveRender = True

        self.R = 51
        self.G = 0
        self.B = 102

        self.img  = np.zeros((H, W, 3), dtype=np.uint8)
        self.zbuf = np.full((H, W), np.inf, dtype=np.float64)

    def render(self,scene: Scene):


        v_new = self.rotateImage(scene, self.shiftX, self.shiftY, self.shiftZ,
                                  self.alpha,self.betta,self.gamma)
        
        n_new = normalise(v_new, scene.faces, len(v_new))
                
        renderScenePerspective(
                    v_new,
                    scene.faces,
                    n_new,
                    scene.light,
                    scene.textureMap,
                    scene.texture,
                    scene.textNum,
                    self.scaleX, self.scaleY,
                    self.zbuf,
                    self.img, 
                )
        
    def renderParallel(self, scene: Scene):
        v_new = self.rotateImage(scene, self.shiftX, self.shiftY, self.shiftZ,
                                          self.alpha,self.betta,self.gamma)
        n_new = normalise(v_new, scene.faces, len(v_new))
        
        renderSceneParallel(v_new,
                            scene.faces,
                            n_new,
                            scene.light,
                            scene.texture,
                            scene.textureMap,
                            scene.textNum,
                            self.scaleX,
                            self.invertY,
                            self.zbuf,
                            self.img,
                            )
        
    def clearScene(self):
        self.img  = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        self.zbuf = np.full((self.H, self.W), np.inf, dtype=np.float64)

    def rotateImage(self,
                    scene,
                    shiftX:np.float64,
                    shiftY:np.float64,
                    shiftZ:np.float64,
                    alpha:np.float64,
                    betta:np.float64,
                    gamma:np.float64
                    ):
        
        
        vertexNew = []
        for vert in scene.vertex:
            vertexNew.append(rotate(vert[0], vert[1], vert[2],
                   shiftX,shiftY,shiftZ,
                   alpha,betta,gamma))
        return np.array(vertexNew)
    
class APP:
    def __init__(self, scene, renderer: Renderer, win_w = 900, win_h = 900):
            self.scene = scene
            self.renderer = renderer
    
            # Оставляем как есть
            # Окно верхнего уровня
            self.root = tk.Tk()
            # Размеры окна
            self.root.geometry(f"{win_w}x{win_h}")
            # Область для рисования внутри окна
            self.canvas = tk.Canvas(self.root, bg='black', highlightthickness=0)
            self.canvas.pack(fill='both', expand=True)
            self.canvas.focus_set()
            # Обновление изображения при изменении размеров окна
            self.canvas.bind('<Configure>', lambda e: self._refit())
            # Привязка обработчика клавиш
            self.root.bind('<Key>', self.on_key)
    
            # Изображение внутри окна
            self.photo = None
            self.full_image = None
    
            self.render()
    
    def on_key(self, event):
        k = event.keysym
        
        if k == 'x':
            self.renderer.alpha += 45
            
        elif k == 'y':
            self.renderer.betta += 45
        elif k == 'z':
            self.renderer.gamma += 45
        

        elif k == 'a':
            self.renderer.shiftX -= 0.01
        elif k == 'd':
            self.renderer.shiftX += 0.01

        elif k == 's':
            self.renderer.shiftY -= 0.01
        elif k == 'w':
            self.renderer.shiftY += 0.01

        elif k == 'o':
            self.renderer.shiftZ -= 0.1
        elif k == 'l':
            self.renderer.shiftZ += 0.1

        elif k == 'p':
            self.renderer.perspectiveRender = not self.renderer.perspectiveRender
        elif k == 'u':
            self.renderer.scaleX /= 1.1
            self.renderer.scaleY /= 1.1
        elif k == 'b':
            self.renderer.scaleX *= 1.1
            self.renderer.scaleY *= 1.1
        elif k == 'r':
            self.renderer.R = random.randint(0, 255)
            self.renderer.G = random.randint(0, 255)
            self.renderer.B = random.randint(0, 255)
        elif k == 'y':
            self.scene.vertex = self.renderer.rotateImage(self.scene, 0, 0, 0, 0, 180, 0)
            
        elif k == 'space':
            Image.fromarray(self.renderer.img).save('lab5.png')
            return 'break'
        else:
            return

        self.render()
        # Не обрабатываем дальше – return 'break'
        return 'break'

    def render(self):
        self.renderer.clearScene()
        if self.renderer.perspectiveRender:
            self.renderer.render(self.scene)
        else:
            self.renderer.renderParallel(self.scene)

        self.full_image = Image.fromarray(self.renderer.img)
        self._refit()

    # скопировать как есть
    def _refit(self):
        # Если ещё не отрендерилось, пропускаем
        if self.full_image is None: return
        # Ширина и высота области для рисования
        ww = self.canvas.winfo_width()
        wh = self.canvas.winfo_height()
        # Если вдруг сделали область слишком маленькой
        if ww < 10 or wh < 10: return
        # Вписать с сохранением пропорций
        s = min(ww / self.renderer.W, wh / self.renderer.H)
        dw = max(1, int(self.renderer.W * s))
        dh = max(1, int(self.renderer.H * s))
        disp = self.full_image.resize((dw, dh), Image.BILINEAR)
        # Очень важно сохранить ImageTk.PhotoImage(disp) в поле класса
        # Если оно будет локальным, то удалится после выхода сборщиком мусора
        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete('all')
        self.canvas.create_image(ww // 2, wh // 2, image=self.photo)   

    # скопировать как есть
    def run(self):
        self.root.mainloop()
    
if __name__ == '__main__':
    path = Path(__file__).resolve().parent.parent / "model.obj"
    texture = Path(__file__).resolve().parent.parent / "bunny-atlas.jpg"
    
    scene = Scene(path, texture)
    renderer = Renderer(1000, 1000, 5000, 5000)
    renderer.render(scene)

    APP(scene, renderer, 500, 500).run()

    


