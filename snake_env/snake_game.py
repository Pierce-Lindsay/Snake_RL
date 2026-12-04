"""! @file snake_game.py
@brief Implementation of the Snake game visualization using Pygame.

This module extends the base Snake game implementation with a graphical interface,
handling user input, rendering, and game loop management. It provides a playable
Snake game with score display and game over functionality.

@author Tristan Mallet
@date November 2024
"""

import pygame
from collections import deque
import numpy as np
import argparse
import snake as snake

# Initialize Pygame
pygame.init()
pygame.display.set_caption('Snake Game by Tito')

# Game display configuration
FONT_STYLE = pygame.font.SysFont("bahnschrift", 25)  #!< Default font for text rendering

# Color definitions for rendering
WHITE = (255, 255, 255)    #!< Color for snake head
YELLOW = (255, 255, 102)   #!< Unused but available for customization
BLACK = (0, 0, 0)          #!< Color for snake body and text
RED = (213, 50, 80)        #!< Color for food and game over message
GREEN = (0, 255, 0)        #!< Unused but available for customization
BLUE = (50, 153, 213)      #!< Color for background
GRAY = (128, 128, 128)     #!< Dynamic walls


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Snake Game")
    parser.add_argument(
        "--numbered-fruits",
        type=int,
        choices=(3, 4, 5),
        default=None,
        metavar="{3,4,5}",
        help="Start numbered-fruit mode with this many fruits",
    )
    return parser.parse_args(argv)


class SnakeGame(snake.Snake):
    """! @brief Class implementing the graphical interface for Snake game.
    
    This class extends the base Snake implementation with:
    - Pygame-based visualization
    - Keyboard input handling
    - Score display
    - Game over screen
    - Game loop management
    """

    def __init__(self, render=None, numbered_fruits=False, fruit_count=5, bouncing = False):

        """! Initialize the graphical Snake game instance.
        
        Sets up:
        - Pygame display window
        - Game clock for consistent speed
        - Input buffer for smooth controls
        - Initial game state from parent class
        
        @param render Optional parameter for rendering configuration (unused)
        """
        super().__init__(
            numbered_fruits=numbered_fruits,
            fruit_count=fruit_count, moving_fruit=bouncing
        )
        self.numbered_fruits_setting = numbered_fruits
        self.fruit_count_setting = fruit_count
        self.bouncing_setting = bouncing
        self.game_started = False

        self.display = pygame.display.set_mode((self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.close_window = False    #!< Flag to control game window closure
        self.key_buffer = deque()    #!< Buffer for keyboard input processing
        self.fruit_font = pygame.font.SysFont("bahnschrift", 16)
        self.update_window_title()

    def update_window_title(self):
        """! Update the Pygame title without placing status text in the game."""
        mode = (
            f"Numbered Fruits ({self.fruit_count})"
            if self.numbered_fruits else "Classic"
        )
        if self.game_over:
            controls = " - N toggles / 3, 4, 5 selects count / C restarts"
        elif not self.game_started:
            controls = " - N toggles / 3, 4, 5 selects count / Enter starts"
        else:
            controls = ""
        pygame.display.set_caption(
            f"Snake Game - {mode} Mode{controls}"
        )

    def toggle_numbered_fruits_from_menu(self):
        """! Toggle the mode only while the game is not active."""
        if self.game_started:
            return self.numbered_fruits

        self.toggle_numbered_fruits()
        self.numbered_fruits_setting = self.numbered_fruits
        self.update_window_title()
        return self.numbered_fruits

    def select_fruit_count(self, fruit_count):
        """! Select and enable a numbered-fruit count outside active gameplay."""
        if self.game_started:
            return

        self.set_numbered_fruits(True, fruit_count)
        self.numbered_fruits_setting = True
        self.fruit_count_setting = self.fruit_count
        self.update_window_title()

    def display_score(self, score):
        """! Render the current score on screen.
        
        Displays the player's current score in the top-left corner.
        
        @param score Current game score to display
        """
        value = FONT_STYLE.render("Your Score: " + str(score), True, BLACK)
        self.display.blit(value, [0, 0])

    def draw_walls(self):
        """Draw all active dynamic walls."""

        for wall in self.walls:
            for cell in wall:
                print("drawing wall")
                pygame.draw.rect(
                    self.display,
                    GRAY,
                    [cell[0], cell[1], self.SNAKE_BLOCK, self.SNAKE_BLOCK]
                )

    def draw_snake(self):
        """! Render the snake on screen.
        
        Draws the snake with:
        - Black rectangles for body segments
        - White rectangle for head
        - Each segment sized according to SNAKE_BLOCK
        """
        for segment in self.snake_list[:-1]:
            pygame.draw.rect(self.display, BLACK, 
                           [segment[0], segment[1], self.SNAKE_BLOCK, self.SNAKE_BLOCK])
        # Draw snake head in white for visibility
        pygame.draw.rect(self.display, WHITE, 
                        [self.snake_list[-1][0], self.snake_list[-1][1], 
                         self.SNAKE_BLOCK, self.SNAKE_BLOCK])

    def display_message(self, msg, color):
        """! Display a centered message on screen.
        
        Used for game over and other important messages.
        
        @param msg Text message to display
        @param color RGB tuple defining text color
        """
        mesg = FONT_STYLE.render(msg, True, color)
        self.display.blit(mesg, [self.SCREEN_WIDTH / 6, self.SCREEN_HEIGHT / 3])

    def handle_events(self):
        """! Process Pygame events.
        
        Handles:
        - Window close requests
        - Keyboard input events
        Events are stored in key_buffer for later processing.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close_window = True
            if event.type == pygame.KEYDOWN:
                self.key_buffer.append(event.key)

    def process_key_buffer(self):
        """! Process buffered keyboard inputs.
        
        Handles directional inputs with constraints:
        - Cannot reverse direction (e.g., right to left)
        - Updates displacement vector based on input
        - Processes one input per game tick
        """
        if self.key_buffer:
            key = self.key_buffer.popleft()
            if key == pygame.K_LEFT and self.displacement[0] == 0:
                self.displacement[0] = -self.SNAKE_BLOCK
                self.displacement[1] = 0
            elif key == pygame.K_RIGHT and self.displacement[0] == 0:
                self.displacement[0] = self.SNAKE_BLOCK
                self.displacement[1] = 0
            elif key == pygame.K_UP and self.displacement[1] == 0:
                self.displacement[0] = 0
                self.displacement[1] = -self.SNAKE_BLOCK
            elif key == pygame.K_DOWN and self.displacement[1] == 0:
                self.displacement[0] = 0
                self.displacement[1] = self.SNAKE_BLOCK

    def select_wall_count(self):
        """Let the player select the maximum number of walls."""

        while not self.close_window:
            self.display.fill(BLUE)

            title = FONT_STYLE.render("Choose Maximum Walls", True, WHITE)
            option1 = FONT_STYLE.render("Press 1: One Wall", True, WHITE)
            option3 = FONT_STYLE.render("Press 3: Three Walls", True, WHITE)
            option5 = FONT_STYLE.render("Press 5: Five Walls", True, WHITE)

            self.display.blit(title, (55, 60))
            self.display.blit(option1, (85, 120))
            self.display.blit(option3, (85, 160))
            self.display.blit(option5, (85, 200))

            pygame.display.update()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close_window = True
                    return

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_1:
                        self.max_walls = 1
                        return
                    elif event.key == pygame.K_3:
                        self.max_walls = 3
                        return
                    elif event.key == pygame.K_5:
                        self.max_walls = 5
                        return

            self.clock.tick(30)

    def play(self):
        """! Main game loop.
        
        Manages the game flow including:
        - Game over state handling
        - Event processing
        - Game state updates
        - Screen rendering
        - Frame rate control
        """
        print("play")
        while not self.close_window:
            # while not self.game_started:
            #     self.handle_events()
            #     print("handle")
            #     while self.key_buffer:
            #         # key = self.key_buffer.popleft()
            #         # if key == pygame.K_n:
            #         #     self.toggle_numbered_fruits_from_menu()
            #         # elif key in (pygame.K_3, pygame.K_4, pygame.K_5):
            #         #     self.select_fruit_count(key - pygame.K_0)
            #         # elif key == pygame.K_RETURN:
            #         #     self.game_started = True
            #         #     self.update_window_title()
            #         # elif key == pygame.K_q:
            #         #     self.close_window = True

                # self.display.fill(BLUE)
                # pygame.display.update()
                # self.clock.tick(self.SNAKE_SPEED)

                # if self.close_window:
                #     pygame.quit()
                #     quit()

            while self.game_over:
                self.game_started = False
                self.update_window_title()
                self.display.fill(BLUE)
                if self.game_won:
                    self.display_message("You Win! Press Q or C", GREEN)
                else:
                    self.display_message("You Lost! Press Q or C", RED)
                self.display_score(self.snake_length - 1)
                pygame.display.update()

                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q:
                            self.close_window = True
                            self.game_over = False
                        if event.key == pygame.K_c:
                            max_walls = self.max_walls
                            SnakeGame.__init__(self,
                                numbered_fruits=self.numbered_fruits_setting,
                                fruit_count=self.fruit_count_setting,
                                bouncing = self.bouncing_setting
                                    
                            )
                            self.max_walls = max_walls                      
                            self.game_started = True
                            self.update_window_title()
                            self.play()
                        # if event.key == pygame.K_n:
                        #     self.toggle_numbered_fruits_from_menu()
                        # if event.key in (pygame.K_3, pygame.K_4, pygame.K_5):
                        #     self.select_fruit_count(event.key - pygame.K_0)
                        #     selected_walls = self.max_walls
                        #     self.__init__()
                        #     self.max_walls = selected_walls
                        #     return self.play()
            self.handle_events()
            self.process_key_buffer()
            self.process()

            # Render game state
            self.display.fill(BLUE)
            if self.numbered_fruits:
                fruits_to_draw = enumerate(self.fruit_positions, start=1)
            else:
                fruits_to_draw = [(1, self.food_position)]
            for number, position in fruits_to_draw:
                pygame.draw.rect(
                    self.display, RED,
                    [position[0], position[1], self.SNAKE_BLOCK, self.SNAKE_BLOCK])
                if self.numbered_fruits:
                    label = self.fruit_font.render(str(number), True, WHITE)
                    self.display.blit(label, [position[0] + 1, position[1] - 2])

            self.draw_walls()
            self.draw_snake()
            self.display_score(self.snake_length - 1)
            
            pygame.display.update()
            self.clock.tick(self.SNAKE_SPEED)

        pygame.quit()
        quit()

class Bouncing_Snake_Game(SnakeGame):
    def __init__(self):
        super().__init__(numbered_fruits=False, fruit_count= 3, bouncing=True)
class Extra_Walls_Snake_Game(SnakeGame):
    def __init__(self):
        super().__init__(numbered_fruits=False, fruit_count = 3, bouncing=False)
        self.select_wall_count()
class Numbered_Fruit_Game(SnakeGame):
    def __init__(self, number_of_fruits):
        super().__init__(numbered_fruits=True, fruit_count = number_of_fruits, bouncing=False)

if __name__ == "__main__":
    args = parse_args()
    game = None
    args.numbered_fruits = 5
    if args.numbered_fruits is not None:
        game = Numbered_Fruit_Game(args.numbered_fruits)
    else:
        game = Bouncing_Snake_Game()
    game.play()
