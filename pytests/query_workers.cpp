// Exercise exception and lifetime paths that cannot be induced via valid arrays.
#include "query_workers.h"
#include <array>
#include <cassert>
#include <set>

int main() {
  for (int count : {1, 2, 4, 8}) {
    QueryWorkers pool(count);
    std::array<std::thread::id, 8> ids;
    for (int pass = 0; pass < 100; ++pass) {
      // Throw on caller, helper, all lanes, then recover.
      const int mode = pass % 4;
      bool caught = false;
      try {
        pool.run([&](size_t lane, size_t total) {
          ids[lane] = std::this_thread::get_id();
          if (mode == 0 || (mode == 1 && lane == 0) || (mode == 2 && lane == total - 1))
            throw std::logic_error("worker error");
        });
      } catch (const std::logic_error &) {
        caught = true;
      }
      assert(caught == (mode != 3));
      assert(std::set<std::thread::id>(ids.begin(), ids.begin() + pool.size()).size() ==
             pool.size());
    }

    pool.run([&](size_t lane, size_t) {
      if (lane != 0)
        return;
      try {
        pool.run([](size_t, size_t) {});
        assert(false);
      } catch (const std::runtime_error &) {
      }
    });
    pool.close();
    pool.close();
    assert(pool.closed());
  }
}
