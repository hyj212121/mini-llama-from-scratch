#pragma once
#include "model.h"
#include <string>

/**
 * @brief 从指定二进制权重文件 (如 stories15M.bin) 加载模型配置与全部权重
 * 
 * @param checkpoint_path 二进制权重文件路径
 * @param model 输出的模型对象，将被填满配置、权重和初始化的 KV-Cache
 * @return true 加载成功
 * @return false 文件不存在或读取校验失败
 */
bool load_model(const std::string& checkpoint_path, LLaMAModel& model);
