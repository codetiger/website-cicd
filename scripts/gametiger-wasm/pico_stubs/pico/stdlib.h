#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
typedef unsigned int uint;
typedef struct { int unused; } dma_channel_config;
#define FLASH_PAGE_SIZE 256
#define FLASH_SECTOR_SIZE 4096
#define XIP_BASE 0
