#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace {

template <class Engine> class Devices {
    struct Device {
        std::unique_ptr<Engine> engine;
        int limit = 0;
    };

    std::vector<Device> devices;

public:
    void add(std::unique_ptr<Engine> engine) { devices.push_back({ std::move(engine), 0 }); }

    void clear() { devices.clear(); }

    int count() const { return (int)devices.size(); }

    int capacity() const
    {
        int slots = 0;
        for (const auto& device : devices)
            slots += device.limit;
        return slots;
    }

    template <class Prepare> int prepare(Prepare init)
    {
        for (auto& device : devices) {
            device.limit = init(*device.engine);
            if (!device.limit)
                return 1;
        }
        return devices.empty() ? 1 : 0;
    }

    template <class Run> int process(int pair, Run run)
    {
        if (devices.empty())
            return 1;
        if (devices.size() == 1)
            return run(*devices.front().engine);
        const size_t index = (size_t)(pair >= 0 ? pair : 0) % devices.size();
        return run(*devices[index].engine);
    }
};

}
