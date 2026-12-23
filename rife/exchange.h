#pragma once

#include <cstdint>

#include "command.h"
#include "gpu.h"

struct Lost { };

// one packed picture between the cpu and the shaders
// the transfer queue copies it while the shaders of another frame run
class Exchange {
public:
    enum Way { TO_GPU, TO_CPU };

    uint8_t* bytes = nullptr;
    ncnn::VkBufferMemory block = {};
    // the copy to the gpu signals it, the copy to the cpu waits for it
    VkSemaphore handed = 0;

    Exchange(const ncnn::VulkanDevice* gpu, VkDeviceSize size, Way way)
        : Exchange(gpu, way)
    {
        const VkDevice device = gpu->vkdevice();
        // an integrated gpu reads and writes the memory of the cpu
        const bool shared = gpu->info.type() == 1;
        allocate(host, size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!shared)
            allocate(local, size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        void* mapped = nullptr;
        check(ncnn::vkMapMemory(device, host.memory, 0, size, 0, &mapped));
        bytes = (uint8_t*)mapped;
        block.buffer = shared ? host.buffer : local.buffer;
        block.capacity = size;
        block.stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

        VkSemaphoreCreateInfo semaphore = {};
        semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        check(ncnn::vkCreateSemaphore(device, &semaphore, nullptr, &handed));
        VkFenceCreateInfo fence = {};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(ncnn::vkCreateFence(device, &fence, nullptr, &done));

        VkCommandPoolCreateInfo family = {};
        family.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        family.queueFamilyIndex = gpu->info.transfer_queue_family_index();
        check(ncnn::vkCreateCommandPool(device, &family, nullptr, &pool));
        VkCommandBufferAllocateInfo single = {};
        single.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        single.commandPool = pool;
        single.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        single.commandBufferCount = 1;
        check(ncnn::vkAllocateCommandBuffers(device, &single, &commands));
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(ncnn::vkBeginCommandBuffer(commands, &begin));
        if (!shared) {
            const VkBufferCopy whole = { 0, 0, size };
            ncnn::vkCmdCopyBuffer(commands, (way == TO_GPU ? host : local).buffer, (way == TO_GPU ? local : host).buffer, 1, &whole);
        }
        if (way == TO_CPU) {
            VkMemoryBarrier visible = {};
            visible.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            visible.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            ncnn::vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &visible, 0, nullptr, 0, nullptr);
        }
        check(ncnn::vkEndCommandBuffer(commands));
    }

    ~Exchange()
    {
        const VkDevice device = gpu->vkdevice();
        ncnn::vkDestroyCommandPool(device, pool, nullptr);
        ncnn::vkDestroyFence(device, done, nullptr);
        ncnn::vkDestroySemaphore(device, handed, nullptr);
        for (const Memory& half : { host, local }) {
            ncnn::vkDestroyBuffer(device, half.buffer, nullptr);
            ncnn::vkFreeMemory(device, half.memory, nullptr);
        }
    }

    Exchange(const Exchange&) = delete;
    Exchange& operator=(const Exchange&) = delete;

    bool submit()
    {
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo work = {};
        work.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        work.waitSemaphoreCount = way == TO_CPU;
        work.pWaitSemaphores = &handed;
        work.pWaitDstStageMask = &stage;
        work.commandBufferCount = 1;
        work.pCommandBuffers = &commands;
        work.signalSemaphoreCount = way == TO_GPU;
        work.pSignalSemaphores = &handed;
        const uint32_t family = gpu->info.transfer_queue_family_index();
        // a copy to the cpu that waits for its frame must not hold up the pictures of the next one
        const bool other = way == TO_CPU && family != gpu->info.compute_queue_family_index() && gpu->info.transfer_queue_count() > 1;
        VkQueue queue;
        ncnn::vkGetDeviceQueue(gpu->vkdevice(), family, other, &queue);
        return ncnn::vkQueueSubmit(queue, 1, &work, way == TO_CPU ? done : 0) == VK_SUCCESS;
    }

    // only for a copy to the cpu
    bool wait()
    {
        return ncnn::vkWaitForFences(gpu->vkdevice(), 1, &done, VK_TRUE, UINT64_MAX) == VK_SUCCESS
            && ncnn::vkResetFences(gpu->vkdevice(), 1, &done) == VK_SUCCESS;
    }

private:
    struct Memory {
        VkBuffer buffer = 0;
        VkDeviceMemory memory = 0;
    };

    const ncnn::VulkanDevice* const gpu;
    const Way way;
    Memory host, local;
    VkFence done = 0;
    VkCommandPool pool = 0;
    VkCommandBuffer commands = 0;

    Exchange(const ncnn::VulkanDevice* gpu, Way way)
        : gpu(gpu)
        , way(way)
    {
    }

    static void check(VkResult result)
    {
        if (result != VK_SUCCESS)
            throw Lost();
    }

    void allocate(Memory& half, VkDeviceSize size, VkFlags required, VkFlags preferred, VkFlags avoided)
    {
        const uint32_t families[2] = { gpu->info.compute_queue_family_index(), gpu->info.transfer_queue_family_index() };
        const bool two = families[0] != families[1];
        VkBufferCreateInfo buffer = {};
        buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer.size = size;
        buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer.sharingMode = two ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
        buffer.queueFamilyIndexCount = two ? 2 : 0;
        buffer.pQueueFamilyIndices = families;
        check(ncnn::vkCreateBuffer(gpu->vkdevice(), &buffer, nullptr, &half.buffer));
        VkMemoryRequirements needs;
        ncnn::vkGetBufferMemoryRequirements(gpu->vkdevice(), half.buffer, &needs);
        VkMemoryAllocateInfo memory = {};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        memory.allocationSize = needs.size;
        memory.memoryTypeIndex = gpu->find_memory_index(needs.memoryTypeBits, required, preferred, avoided);
        check(ncnn::vkAllocateMemory(gpu->vkdevice(), &memory, nullptr, &half.memory));
        check(ncnn::vkBindBufferMemory(gpu->vkdevice(), half.buffer, half.memory, 0));
    }
};
