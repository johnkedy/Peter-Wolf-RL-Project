
# Maze simulation environment for Reinforcement Learning tutorial
# by Dmitry Soshnikov
# http://soshnikov.com

import matplotlib.pyplot as plt
import numpy as np
import cv2
import random
import math

def clip(min,max,x):
    if x<min:
        return min
    if x>max:
        return max
    return x

def imload(fname,size):
    img = cv2.imread(fname)
    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    img = cv2.resize(img,(size,size),interpolation=cv2.INTER_LANCZOS4)
    img = img / np.max(img)
    return img

def draw_line(dx,dy,size=50):
    p=np.ones((size-2,size-2,3))
    if dx==0:
        dx=0.001
    m = (size-2)//2
    l = math.sqrt(dx*dx+dy*dy)*(size-4)/2
    a = math.atan(dy/dx)
    cv2.line(p,(int(m-l*math.cos(a)),int(m-l*math.sin(a))),(int(m+l*math.cos(a)),int(m+l*math.cos(a))),(0,0,0),1)
    s = -1 if dx<0 else 1
    cv2.circle(p,(int(m+s*l*math.cos(a)),int(m+s*l*math.sin(a))),3,0)
    return p

class Board:
    class Cell:
        ground = 0
        water = 1
        tree = 2
        grass = 3
        apple = 4
        wolf = 5

    def __init__(self,width=10,height=6,size=50,random_fill=0.1, asset_path=""):
        self.width = width
        self.height = height
        self.size = size
        self.board = np.zeros((height,width),dtype='int')
        self.board.fill(Board.Cell.ground)
        self.grid_color = 0.3
        self.grid_thickness = 1
        self.grid_line_type = 8
        self.human = (0,0)
        self.apple = (self.height-1,self.width-1)
        self.wolf = (self.height//2,self.width//2)
        self.board[self.apple[0],self.apple[1]] = Board.Cell.apple
        self.board[self.wolf[0],self.wolf[1]] = Board.Cell.wolf
        self.cells = []
        for i in range(self.height):
            for j in range(self.width):
                if random.random()<random_fill and self.board[i,j] == Board.Cell.ground:
                    self.board[i,j] = random.choice([Board.Cell.water,Board.Cell.tree,Board.Cell.grass])
        
        self.cell_images = {}
        content_size = size - 2
        self.cell_images[Board.Cell.ground] = imload(asset_path+'ground.png',content_size)
        self.cell_images[Board.Cell.water] = imload(asset_path+'water.png',content_size)
        self.cell_images[Board.Cell.tree] = imload(asset_path+'tree.png',content_size)
        self.cell_images[Board.Cell.grass] = imload(asset_path+'grass.png',content_size)
        self.cell_images[Board.Cell.apple] = imload(asset_path+'apple.png',content_size)
        self.cell_images[Board.Cell.wolf] = imload(asset_path+'wolf.png',content_size)
        self.wolf_image = imload(asset_path+'wolf_only.png',content_size)
        self.peter_image = imload(asset_path+'peter.png',content_size)
        self.frame_no = 0

    def at(self,pos=None):
        if not pos:
            pos = self.human
        return self.board[pos[0],pos[1]]

    def random_start(self):
        while True:
            self.human = (random.randint(0,self.height-1),random.randint(0,self.width-1))
            if self.at() == Board.Cell.ground:
                return

    def move(self,pos,action):
        y,x = pos
        dy,dx = action

        new_y = y+dy
        new_x = x+dx
        
        # Check if the intended move is into a water cell, but only if the target is in bounds.
        is_in_bounds = (0 <= new_y < self.height) and (0 <= new_x < self.width)
        
        if is_in_bounds and self.at((new_y, new_x)) == Board.Cell.water:
            return pos # Hitting water, stay put
        
        # If not water (or if out of bounds), apply clipping. 
        # Clipping handles hitting the outer wall by returning the boundary cell's index.
        return (clip(0,self.height-1,y+dy),clip(0,self.width-1,x+dx))

    def move_human(self,action):
        self.human = self.move(self.human,action)

    def image(self,Q=None):
        img = np.zeros((self.height*self.size,self.width*self.size,3))
        for i in range(self.height):
            for j in range(self.width):
                cell_type = self.board[i,j]
                l = self.cell_images[cell_type]
                if (i,j) != self.wolf and cell_type == Board.Cell.wolf: # we don't draw wolf tile
                    l = self.cell_images[Board.Cell.ground]
                
                if Q is not None:
                    q_vals = Q[i,j,:]
                    max_q = np.max(q_vals)
                    max_q_val = max(max_q,0.001)
                    
                    if np.sum(q_vals)>0:
                        l = np.zeros((self.size-2,self.size-2,3))
                        m = (self.size-2)//2
                        
                        scale = np.sum(q_vals)
                        for k in range(len(q_vals)):
                            dx,dy = self.actions_list[k]
                            if dx==0 and dy==0: continue
                            
                            color = [0,0,0]
                            # Arrow color proportional to Q-value magnitude
                            # Color is set to Green if Q-value > 0, Red otherwise.
                            if q_vals[k]>0:
                                color[1] = clip(0,1,q_vals[k]/max_q_val)
                            else:
                                color[0] = clip(0,1,-q_vals[k]/max_q_val)
                                
                            
                            l = np.copy(l)
                            a = math.atan2(dy,dx)
                            l_len = (self.size-4)/2
                            
                            thickness = 1
                            if q_vals[k] == max_q and max_q>0:
                                thickness = 2

                            # Draw Arrow
                            cv2.line(l,(int(m-l_len*math.cos(a)),int(m-l_len*math.sin(a))),
                                      (int(m+l_len*math.cos(a)),int(m+l_len*math.sin(a))), color, thickness)
                            s = -1 
                            cv2.circle(l,(int(m+s*l_len*math.cos(a)),int(m+s*l_len*math.sin(a))),3,color,thickness)
                        
                        
                img[i*self.size+1:(i+1)*self.size-1,j*self.size+1:(j+1)*self.size-1] = l

                if (i,j) == self.human:
                    img[i*self.size+1:(i+1)*self.size-1,j*self.size+1:(j+1)*self.size-1] += self.peter_image
                if (i,j) == self.wolf:
                    img[i*self.size+1:(i+1)*self.size-1,j*self.size+1:(j+1)*self.size-1] += self.wolf_image


        # Draw grid
        # Draw horizontal lines (from 0 up to self.height-1, plus the final border line)
        for i in range(self.height): 
            img[i*self.size,:] = 0.3
        img[self.height*self.size-1,:] = 0.3 # Final bottom border line
        
        # Draw vertical lines (from 0 up to self.width-1, plus the final border line)
        for j in range(self.width): 
            img[:,j*self.size] = 0.3 
        img[:,self.width*self.size-1] = 0.3 # Final right border line
            
        return img

    def plot(self,Q=None):
        plt.figure(figsize=(11,6))
        plt.imshow(self.image(Q),interpolation='hanning')

    def saveimage(self,filename,Q=None):
        cv2.imwrite(filename,255*self.image(Q)[...,::-1])

    def walk(self,policy,save_to=None,start=None):
        n = 0
        if start:
            self.human = start
        else:
            self.random_start()

        while True:
            if save_to:
                self.saveimage(save_to.format(self.frame_no))
                self.frame_no+=1
            if self.at() == Board.Cell.apple:
                return n # success!
            if self.at() in [Board.Cell.wolf]:
                return -1 # failure
            if n>1000:
                return n # too many steps

            action_idx = policy(self.human)
            self.move_human(self.actions_list[action_idx])
            n += 1
