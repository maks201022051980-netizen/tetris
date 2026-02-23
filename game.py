import pygame
import pandas as pd
from sklearn.neural_network import MLPRegressor
import random
import csv
import os
import numpy as np

# --- 1. Обучение нейросети ---
def train_model():
    if os.path.exists('tetris_stats.csv') and os.path.getsize('tetris_stats.csv') > 100:
        data = pd.read_csv('tetris_stats.csv')
        if len(data) > 20:
            X = data[["Holes", "Bumpiness", "X_Pos"]]
            y = data['Move_Score']
            # Нейросеть с 3 слоями для более сложной логики
            nn = MLPRegressor(hidden_layer_sizes=(20, 20, 10), max_iter=2000, random_state=1)
            nn.fit(X, y)
            return nn
    return None

# --- 2. Логика игры ---
SCREEN_WIDTH = 300
SCREEN_HEIGHT = 600
BLOCK_SIZE = 30
GRID_WIDTH = SCREEN_WIDTH // BLOCK_SIZE
GRID_HEIGHT = SCREEN_HEIGHT // BLOCK_SIZE

SHAPES = [
    [[1, 1, 1, 1]], [[1, 1], [1, 1]], [[0, 1, 0], [1, 1, 1]],
    [[0, 1, 1], [1, 1, 0]], [[1, 1, 0], [0, 1, 1]],
    [[1, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 1]]
]

class Tetris:
    def __init__(self, model):
        self.grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]
        self.model = model
        self.game_over = False
        self.new_piece()

    def new_piece(self):
        self.current_shape = random.choice(SHAPES)
        self.current_x = GRID_WIDTH // 2 - len(self.current_shape[0]) // 2
        self.current_y = 0
        # Как только появилась фигура — просим нейросеть выбрать лучший X
        if self.model:
            self.current_x = self.get_best_move()

    def check_collision(self, dx=0, dy=0, shape=None, x=None, y=None):
        shape = shape or self.current_shape
        curr_x = x if x is not None else self.current_x
        curr_y = y if y is not None else self.current_y
        
        for r, row in enumerate(shape):
            for c, val in enumerate(row):
                if val:
                    nx, ny = curr_x + c + dx, curr_y + r + dy
                    if nx < 0 or nx >= GRID_WIDTH or ny >= GRID_HEIGHT: return True
                    if ny >= 0 and self.grid[ny][nx]: return True
        return False

    def get_best_move(self):
        """Симуляция всех X и выбор лучшего через нейросеть"""
        best_score = -float('inf')
        best_x = self.current_x
        
        # Проверяем все возможные горизонтальные позиции
        for x in range(GRID_WIDTH - len(self.current_shape[0]) + 1):
            # Симулируем падение до упора вниз для этого X
            y = 0
            while not self.check_collision(dy=1, x=x, y=y):
                y += 1
            
            # Временно "приземляем" фигуру для замера параметров
            temp_holes, temp_bump = self.simulate_metrics(x, y)
            
            # Спрашиваем нейросеть
            prediction = self.model.predict([[temp_holes, temp_bump, x]])[0]
            
            if prediction > best_score:
                best_score = prediction
                best_x = x
        return best_x

    def simulate_metrics(self, x, y):
        """Временный расчет параметров без изменения основной сетки"""
        temp_grid = [row[:] for row in self.grid]
        for r, row in enumerate(self.current_shape):
            for c, val in enumerate(row):
                if val: temp_grid[y + r][x + c] = 1
        
        # Считаем Holes
        holes = 0
        for c in range(GRID_WIDTH):
            found = False
            for r in range(GRID_HEIGHT):
                if temp_grid[r][c]: found = True
                elif found and not temp_grid[r][c]: holes += 1
        
        # Считаем Bumpiness
        heights = []
        for c in range(GRID_WIDTH):
            h = 0
            for r in range(GRID_HEIGHT):
                if temp_grid[r][c]: h = GRID_HEIGHT - r; break
            heights.append(h)
        bump = sum(abs(heights[i] - heights[i+1]) for i in range(len(heights)-1))
        
        return holes, bump

    def freeze(self):
        for r, row in enumerate(self.current_shape):
            for c, val in enumerate(row):
                if val: self.grid[self.current_y + r][self.current_x + c] = 1
        
        # Сохраняем данные для дообучения в будущем
        h, b = self.simulate_metrics(self.current_x, self.current_y)
        with open('tetris_stats.csv', 'a', newline='') as f:
            csv.writer(f).writerow([h, b, self.current_x, -(h*5 + b*2)])
            
        self.clear_lines()
        self.new_piece()
        if self.check_collision(): self.game_over = True

    def clear_lines(self):
        self.grid = [row for row in self.grid if any(v == 0 for v in row)]
        while len(self.grid) < GRID_HEIGHT: self.grid.insert(0, [0 for _ in range(GRID_WIDTH)])

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    nn_model = train_model()
    game = Tetris(nn_model)
    
    # Ускорим бота, чтобы смотреть было интереснее
    fall_speed = 50 if nn_model else 500 
    last_fall = pygame.time.get_ticks()

    while not game.game_over:
        screen.fill((0, 0, 0))
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT: pygame.quit(); return

        if pygame.time.get_ticks() - last_fall > fall_speed:
            if not game.check_collision(dy=1): game.current_y += 1
            else: game.freeze()
            last_fall = pygame.time.get_ticks()

        # Отрисовка
        for r, row in enumerate(game.grid):
            for c, val in enumerate(row):
                if val: pygame.draw.rect(screen, (255, 255, 255), (c*BLOCK_SIZE, r*BLOCK_SIZE, BLOCK_SIZE-1, BLOCK_SIZE-1))
        for r, row in enumerate(game.current_shape):
            for c, val in enumerate(row):
                if val: pygame.draw.rect(screen, (0, 255, 0), ((game.current_x+c)*BLOCK_SIZE, (game.current_y+r)*BLOCK_SIZE, BLOCK_SIZE-1, BLOCK_SIZE-1))
        
        pygame.display.flip()
    pygame.quit()

if __name__ == "__main__":
    main()
