"""
配置参数
"""

class Config:
    GRID_WIDTH = 20
    GRID_HEIGHT = 20
    
    OBSTACLE_DENSITY = 0.2
    
    DYNAMIC_OBSTACLE_COUNT = 3
    
    LLM_API_KEY = "your-api-key-here"
    LLM_MODEL = "gpt-4"
    LLM_TEMPERATURE = 0.7
    
    DIAGONAL_MOVEMENT = True
    
    COST_STRAIGHT = 1
    COST_DIAGONAL = 1.414
    
    VISUALIZATION = True
    OUTPUT_DIR = "results"
