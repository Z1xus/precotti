#pragma once

#include <cstdint>
#include <optional>

#include "command.h"
#include "gpu.h"

#include "yuv.h"

struct Lost {
    VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
};

inline void check(VkResult result)
{
    if (result != VK_SUCCESS)
        throw Lost { result };
}

template <class T, auto* destroy> struct Owned {
    const VkDevice device;
    T handle = 0;

    explicit Owned(VkDevice device)
        : device(device)
    {
    }

    ~Owned() { (*destroy)(device, handle, nullptr); }

    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;

    operator T() const { return handle; }

    template <class Create, class Info> void create(Create make, const Info& info)
    {
        T made;
        check(make(device, &info, nullptr, &made));
        handle = made;
    }
};

using Memory = Owned<VkDeviceMemory, &ncnn::vkFreeMemory>;

inline void allocate(const ncnn::VulkanDevice* gpu, Memory& memory, const VkMemoryRequirements& needs, VkFlags required, VkFlags preferred, VkFlags avoided)
{
    VkMemoryAllocateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize = needs.size;
    info.memoryTypeIndex = gpu->find_memory_index(needs.memoryTypeBits, required, preferred, avoided);
    if (info.memoryTypeIndex == UINT32_MAX)
        throw Lost();
    memory.create(ncnn::vkAllocateMemory, info);
}

// the queue families that use what the transfer queue copies
struct Families {
    uint32_t list[2];

    explicit Families(const ncnn::VulkanDevice* gpu)
        : list { gpu->info.compute_queue_family_index(), gpu->info.transfer_queue_family_index() }
    {
    }

    template <class Info> void share(Info& info) const
    {
        if (list[0] == list[1])
            return;
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = list;
    }
};

struct Buffer {
    enum Place { HOST, LOCAL };

    Memory memory;
    Owned<VkBuffer, &ncnn::vkDestroyBuffer> buffer;
    uint8_t* bytes = nullptr;

    Buffer(const ncnn::VulkanDevice* gpu, VkDeviceSize size, Place place)
        : memory(gpu->vkdevice())
        , buffer(gpu->vkdevice())
    {
        VkBufferCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const Families families(gpu);
        families.share(info);
        const VkDevice device = gpu->vkdevice();
        buffer.create(ncnn::vkCreateBuffer, info);
        VkMemoryRequirements needs;
        ncnn::vkGetBufferMemoryRequirements(device, buffer, &needs);
        if (place == HOST)
            allocate(gpu, memory, needs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        else
            allocate(gpu, memory, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        check(ncnn::vkBindBufferMemory(device, buffer, memory, 0));
        if (place == LOCAL)
            return;
        void* mapped = nullptr;
        check(ncnn::vkMapMemory(device, memory, 0, size, 0, &mapped));
        bytes = (uint8_t*)mapped;
    }
};

// an image that the shaders read with the linear filter of the gpu
struct Texture {
    enum Writer { SHADER, TRANSFER };

    Memory memory;
    Owned<VkImage, &ncnn::vkDestroyImage> image;
    Owned<VkImageView, &ncnn::vkDestroyImageView> view;
    const int w, h;
    const VkFormat format;
    size_t size = 0;

    static VkImageUsageFlags usage(Writer writer)
    {
        return VK_IMAGE_USAGE_SAMPLED_BIT | (writer == SHADER ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    }

    static bool supported(VkPhysicalDevice device, int w, int h, VkFormat format, Writer writer)
    {
        VkFormatProperties features;
        ncnn::vkGetPhysicalDeviceFormatProperties(device, format, &features);
        VkImageFormatProperties limits;
        if (!(features.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
            return false;
        const VkResult result
            = ncnn::vkGetPhysicalDeviceImageFormatProperties(device, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage(writer), 0, &limits);
        return result == VK_SUCCESS && (uint32_t)w <= limits.maxExtent.width && (uint32_t)h <= limits.maxExtent.height;
    }

    Texture(const ncnn::VulkanDevice* gpu, int w, int h, VkFormat format, Writer writer)
        : memory(gpu->vkdevice())
        , image(gpu->vkdevice())
        , view(gpu->vkdevice())
        , w(w)
        , h(h)
        , format(format)
    {
        VkImageCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = { (uint32_t)w, (uint32_t)h, 1 };
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage(writer);
        const Families families(gpu);
        if (writer == TRANSFER)
            families.share(info);
        const VkDevice device = gpu->vkdevice();
        image.create(ncnn::vkCreateImage, info);
        VkMemoryRequirements needs;
        ncnn::vkGetImageMemoryRequirements(device, image, &needs);
        size = needs.size;
        allocate(gpu, memory, needs, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        check(ncnn::vkBindImageMemory(device, image, memory, 0));
        VkImageViewCreateInfo whole = {};
        whole.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        whole.image = image;
        whole.viewType = VK_IMAGE_VIEW_TYPE_2D;
        whole.format = format;
        whole.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        view.create(ncnn::vkCreateImageView, whole);
    }

    // ncnn follows the state of an image here, so each frame uses its own one
    ncnn::VkImageMemory state(bool written) const
    {
        ncnn::VkImageMemory state = {};
        state.image = image;
        state.imageview = view;
        state.width = w;
        state.height = h;
        state.depth = 1;
        state.format = format;
        // ncnn destroys an image without references
        state.refcount = 1;
        state.access_flags = written ? VK_ACCESS_SHADER_READ_BIT : 0;
        state.image_layout = written ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        state.stage_flags = written ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        return state;
    }
};

// commands that the transfer queue runs again for each picture, while the shaders of another frame run
struct Transfer {
    const ncnn::VulkanDevice* const gpu;
    // between the copy and the shaders
    Owned<VkSemaphore, &ncnn::vkDestroySemaphore> handed;
    Owned<VkCommandPool, &ncnn::vkDestroyCommandPool> pool;
    VkCommandBuffer commands = 0;

    explicit Transfer(const ncnn::VulkanDevice* gpu)
        : gpu(gpu)
        , handed(gpu->vkdevice())
        , pool(gpu->vkdevice())
    {
        const VkDevice device = gpu->vkdevice();
        VkSemaphoreCreateInfo semaphore = {};
        semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        handed.create(ncnn::vkCreateSemaphore, semaphore);
        VkCommandPoolCreateInfo family = {};
        family.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        family.queueFamilyIndex = gpu->info.transfer_queue_family_index();
        pool.create(ncnn::vkCreateCommandPool, family);
        VkCommandBufferAllocateInfo single = {};
        single.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        single.commandPool = pool;
        single.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        single.commandBufferCount = 1;
        check(ncnn::vkAllocateCommandBuffers(device, &single, &commands));
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(ncnn::vkBeginCommandBuffer(commands, &begin));
    }
};

// the textures of a picture, and the way there from the cpu
struct Upload : Transfer {
    static constexpr VkFormat luma_formats[] = { VK_FORMAT_R8_UNORM, VK_FORMAT_R16_UNORM };
    static constexpr VkFormat chroma_formats[] = { VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16G16_UNORM };

    Buffer staging;
    Texture luma, chroma;

    Upload(const ncnn::VulkanDevice* gpu, const YuvLayout& yuv)
        : Transfer(gpu)
        , staging(gpu, yuv.packed_size, Buffer::HOST)
        , luma(gpu, yuv.width, yuv.height, luma_formats[yuv.depth > 8], Texture::TRANSFER)
        , chroma(gpu, yuv.width >> yuv.half, yuv.height >> yuv.half, chroma_formats[yuv.depth > 8], Texture::TRANSFER)
    {
        const VkImage images[2] = { luma.image, chroma.image };
        VkImageMemoryBarrier barriers[2] = {};
        for (int plane = 0; plane < 2; plane++) {
            barriers[plane].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barriers[plane].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[plane].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barriers[plane].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barriers[plane].srcQueueFamilyIndex = barriers[plane].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[plane].image = images[plane];
            barriers[plane].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        }
        ncnn::vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
        for (int plane = 0; plane < 2; plane++) {
            const int half = plane ? yuv.half : 0;
            VkBufferImageCopy whole = {};
            whole.bufferOffset = plane ? yuv.chroma_start() * (yuv.depth > 8 ? 2 : 1) : 0;
            whole.bufferRowLength = yuv.pitch >> half;
            whole.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            whole.imageExtent = { (uint32_t)yuv.width >> half, (uint32_t)yuv.height >> half, 1 };
            ncnn::vkCmdCopyBufferToImage(commands, staging.buffer, images[plane], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
            barriers[plane].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[plane].dstAccessMask = 0;
            barriers[plane].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barriers[plane].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        ncnn::vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
        check(ncnn::vkEndCommandBuffer(commands));
    }

    bool submit() const
    {
        VkSubmitInfo work = {};
        work.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        work.commandBufferCount = 1;
        work.pCommandBuffers = &commands;
        work.signalSemaphoreCount = 1;
        work.pSignalSemaphores = &handed.handle;
        VkQueue queue;
        ncnn::vkGetDeviceQueue(gpu->vkdevice(), gpu->info.transfer_queue_family_index(), 0, &queue);
        return ncnn::vkQueueSubmit(queue, 1, &work, 0) == VK_SUCCESS;
    }
};

// the memory where the shaders write a picture, and the way from there to the cpu
struct Download : Transfer {
    Buffer host;
    // an integrated gpu writes to the memory of the cpu
    std::optional<Buffer> local;
    ncnn::VkBufferMemory block = {};
    Owned<VkFence, &ncnn::vkDestroyFence> done;

    Download(const ncnn::VulkanDevice* gpu, VkDeviceSize size)
        : Transfer(gpu)
        , host(gpu, size, Buffer::HOST)
        , done(gpu->vkdevice())
    {
        if (gpu->info.type() != 1) {
            local.emplace(gpu, size, Buffer::LOCAL);
            const VkBufferCopy whole = { 0, 0, size };
            ncnn::vkCmdCopyBuffer(commands, local->buffer, host.buffer, 1, &whole);
        }
        VkMemoryBarrier visible = {};
        visible.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        visible.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        ncnn::vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &visible, 0, nullptr, 0, nullptr);
        check(ncnn::vkEndCommandBuffer(commands));

        block.buffer = local ? local->buffer : host.buffer;
        block.capacity = size;
        block.stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkFenceCreateInfo fence = {};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        done.create(ncnn::vkCreateFence, fence);
    }

    bool submit() const
    {
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo work = {};
        work.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        work.waitSemaphoreCount = 1;
        work.pWaitSemaphores = &handed.handle;
        work.pWaitDstStageMask = &stage;
        work.commandBufferCount = 1;
        work.pCommandBuffers = &commands;
        const uint32_t family = gpu->info.transfer_queue_family_index();
        // a copy that waits for its frame must not hold up the pictures of the next one
        const bool other = family != gpu->info.compute_queue_family_index() && gpu->info.transfer_queue_count() > 1;
        VkQueue queue;
        ncnn::vkGetDeviceQueue(gpu->vkdevice(), family, other, &queue);
        return ncnn::vkQueueSubmit(queue, 1, &work, done) == VK_SUCCESS;
    }

    bool wait() const
    {
        return ncnn::vkWaitForFences(gpu->vkdevice(), 1, &done.handle, VK_TRUE, UINT64_MAX) == VK_SUCCESS
            && ncnn::vkResetFences(gpu->vkdevice(), 1, &done.handle) == VK_SUCCESS;
    }
};
