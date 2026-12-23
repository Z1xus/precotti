function(patch file before after)
    file(READ ${file} text)
    string(FIND "${text}" "${after}" done)
    if(NOT done EQUAL -1)
        return()
    endif()
    string(REPLACE "${before}" "${after}" patched "${text}")
    if(patched STREQUAL text)
        message(FATAL_ERROR "ncnn changed: ${before}")
    endif()
    file(WRITE ${file} "${patched}")
endfunction()

patch(src/platform.h.in
    "#include <stdio.h>\n#define NCNN_LOGE(...) do { \\\n    fprintf(stderr, ##__VA_ARGS__); fprintf(stderr, \"\\n\"); } while(0)"
    "#include <stdio.h>\n#ifdef __cplusplus\nextern \"C\"\n#endif\nvoid rife_log(const char* format, ...);\n#define NCNN_LOGE(...) rife_log(__VA_ARGS__)")

# a frame is on its way to the gpu before the last one is done
patch(src/command.h
    "    int submit_and_wait();\n\n    int reset();\n\n    uint64_t pending_dispatch_total() const;"
    "    int submit(const std::vector<VkSemaphore>& before, VkSemaphore after);\n    int wait();\n    int submit_and_wait() { return submit({}, 0) || wait() ? -1 : 0; }\n\n    int reset();\n\n    uint64_t pending_dispatch_total() const;")
patch(src/command.cpp
    "int VkCompute::submit_and_wait()\n{\n"
    "int VkCompute::submit(const std::vector<VkSemaphore>& before, VkSemaphore after)\n{\n")
patch(src/command.cpp
    "compute_queue);\n\n    // wait\n    {"
    "compute_queue);\n    return 0;\n}\n\nint VkCompute::wait()\n{\n    {")
patch(src/command.cpp
    "\n\n        VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);"
    "\n\n        const std::vector<VkPipelineStageFlags> stages(before.size(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);\n        submitInfo.waitSemaphoreCount = (uint32_t)before.size();\n        submitInfo.pWaitSemaphores = before.data();\n        submitInfo.pWaitDstStageMask = stages.data();\n        submitInfo.signalSemaphoreCount = after ? 1 : 0;\n        submitInfo.pSignalSemaphores = &after;\n\n        VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);")

# a shader without its bindings must not be left out silently
patch(src/command.cpp
    "NCNN_LOGE(\"vkCreateDescriptorPool failed %d\", ret);\n                    return;"
    "NCNN_LOGE(\"vkCreateDescriptorPool failed %d\", ret);\n                    throw std::bad_alloc();")
patch(src/command.cpp
    "NCNN_LOGE(\"vkAllocateDescriptorSets failed %d\", ret);\n                    return;"
    "NCNN_LOGE(\"vkAllocateDescriptorSets failed %d\", ret);\n                    d->descriptor_pools.pop_back();\n                    vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool, 0);\n                    throw std::bad_alloc();")

# rife reads its pictures with the filter of the gpu, the shaders of ncnn read an image only at whole pixels
patch(src/gpu.cpp
    "samplerCreateInfo.magFilter = VK_FILTER_NEAREST;\n        samplerCreateInfo.minFilter = VK_FILTER_NEAREST;"
    "samplerCreateInfo.magFilter = VK_FILTER_LINEAR;\n        samplerCreateInfo.minFilter = VK_FILTER_LINEAR;")
