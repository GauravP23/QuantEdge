#include <catch2/catch_test_macros.hpp>
#include "quantedge/matching/Order_Book.hpp"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static Order_Id id(uint64_t v)  { return Order_Id(v); }
static Price    px(int32_t v)   { return Price(v); }
static Quantity qty(uint32_t v) { return Quantity(v); }

// Adds a limit order the test only needs to rest in the book.
static void rest(Order_Book& book, uint64_t oid, Side side, int32_t price, uint32_t q) {
    REQUIRE(book.addLimitOrder(id(oid), side, px(price), qty(q)).result == AddResult::Ok);
}

// ---------------------------------------------------------------------------
// Add & Cancel
// ---------------------------------------------------------------------------
TEST_CASE("Add a limit order and cancel it", "[cancel]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 10);

    REQUIRE(book.size() == 1);
    REQUIRE(book.cancelOrder(id(1)) == CancelResult::Ok);
    REQUIRE(book.empty());
}

TEST_CASE("Cancel non-existent order returns NotFound", "[cancel]") {
    Order_Book book;
    REQUIRE(book.cancelOrder(id(99)) == CancelResult::NotFound);
}

TEST_CASE("Cancel a fully filled order returns NotFound", "[cancel]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);
    (void)book.addLimitOrder(id(2), Side::Sell, px(100), qty(5));
    // Filled orders leave the book immediately.
    REQUIRE(book.cancelOrder(id(1)) == CancelResult::NotFound);
}

TEST_CASE("Cancel after a partial fill removes the remainder", "[cancel]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 10);
    (void)book.addLimitOrder(id(2), Side::Sell, px(100), qty(4));

    REQUIRE(book.cancelOrder(id(1)) == CancelResult::Ok);
    REQUIRE(book.empty());
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------
TEST_CASE("Duplicate order ID is rejected and the book is unchanged", "[validation]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);

    REQUIRE(book.addLimitOrder(id(1), Side::Buy, px(101), qty(5)).result == AddResult::DuplicateId);
    REQUIRE(book.addMarketOrder(id(1), Side::Sell, qty(5)).result == AddResult::DuplicateId);
    REQUIRE(book.size() == 1);

    // The original order is intact and still matches normally.
    auto r = book.addLimitOrder(id(2), Side::Sell, px(100), qty(5));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getBuyerId() == id(1));
    REQUIRE(book.empty());
}

TEST_CASE("Zero quantity and negative prices are rejected", "[validation]") {
    Order_Book book;
    REQUIRE(book.addLimitOrder(id(1), Side::Buy, px(100), qty(0)).result == AddResult::ZeroQuantity);
    REQUIRE(book.addLimitOrder(id(2), Side::Buy, px(-5), qty(1)).result == AddResult::InvalidPrice);
    REQUIRE(book.addMarketOrder(id(3), Side::Buy, qty(0)).result == AddResult::ZeroQuantity);
    REQUIRE(book.empty());
}

// ---------------------------------------------------------------------------
// Exact and partial fills
// ---------------------------------------------------------------------------
TEST_CASE("Matching buy and sell at same price produces one trade", "[match]") {
    Order_Book book;
    auto r1 = book.addLimitOrder(id(1), Side::Buy, px(100), qty(5));
    REQUIRE(r1.trades.empty());
    REQUIRE(r1.resting == qty(5));

    auto r2 = book.addLimitOrder(id(2), Side::Sell, px(100), qty(5));
    REQUIRE(r2.trades.size() == 1);
    REQUIRE(r2.resting == qty(0));

    const Trade& tr = r2.trades[0];
    REQUIRE(tr.getBuyerId()  == id(1));
    REQUIRE(tr.getSellerId() == id(2));
    REQUIRE(tr.getPrice()    == px(100));
    REQUIRE(tr.getQuantity() == qty(5));

    REQUIRE(book.empty());
}

TEST_CASE("Partial fill leaves remainder in book", "[match]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 10);
    auto r = book.addLimitOrder(id(2), Side::Sell, px(100), qty(6));

    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getQuantity() == qty(6));

    // Order 1 has 4 remaining; order 2 is gone
    REQUIRE(book.size() == 1);
    REQUIRE(book.cancelOrder(id(1)) == CancelResult::Ok);
    REQUIRE(book.cancelOrder(id(2)) == CancelResult::NotFound);
}

TEST_CASE("Aggressive order sweeps several levels, then rests the remainder", "[match]") {
    Order_Book book;
    rest(book, 1, Side::Sell, 100, 3);
    rest(book, 2, Side::Sell, 101, 3);
    rest(book, 3, Side::Sell, 105, 3);   // above the buyer's limit

    auto r = book.addLimitOrder(id(4), Side::Buy, px(102), qty(10));
    REQUIRE(r.trades.size() == 2);
    REQUIRE(r.trades[0].getPrice() == px(100));
    REQUIRE(r.trades[1].getPrice() == px(101));
    REQUIRE(r.resting == qty(4));        // 10 - 3 - 3 rests at 102

    // The remainder rests at 102 and is now the best bid.
    auto s = book.addLimitOrder(id(5), Side::Sell, px(102), qty(4));
    REQUIRE(s.trades.size() == 1);
    REQUIRE(s.trades[0].getBuyerId() == id(4));
    REQUIRE(s.trades[0].getPrice() == px(102));
}

TEST_CASE("A limit order never trades through its limit price", "[match]") {
    Order_Book book;
    rest(book, 1, Side::Sell, 105, 5);

    auto r = book.addLimitOrder(id(2), Side::Buy, px(100), qty(5));
    REQUIRE(r.trades.empty());
    REQUIRE(book.size() == 2);
}

// ---------------------------------------------------------------------------
// Price-time priority
// ---------------------------------------------------------------------------
TEST_CASE("Price priority: higher bid matches before lower bid", "[priority]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 99, 5);    // lower
    rest(book, 2, Side::Buy, 101, 5);   // higher -> traded first

    auto r = book.addLimitOrder(id(3), Side::Sell, px(99), qty(5));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getBuyerId() == id(2));
}

TEST_CASE("Time priority: earlier order at same price matches first", "[priority]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);   // arrived first
    rest(book, 2, Side::Buy, 100, 5);   // arrived second

    auto r = book.addLimitOrder(id(3), Side::Sell, px(100), qty(5));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getBuyerId() == id(1));
}

// ---------------------------------------------------------------------------
// Trade price: always the resting (passive) order's price
// ---------------------------------------------------------------------------
TEST_CASE("Aggressive buyer trades at the resting ask price", "[price]") {
    Order_Book book;
    rest(book, 1, Side::Sell, 100, 5);
    auto r = book.addLimitOrder(id(2), Side::Buy, px(105), qty(5));

    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getPrice() == px(100));
}

TEST_CASE("Aggressive seller trades at the resting bid price", "[price]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 105, 5);
    auto r = book.addLimitOrder(id(2), Side::Sell, px(100), qty(5));

    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getPrice() == px(105));   // was 100 before the fix
    REQUIRE(r.trades[0].getBuyerId() == id(1));
    REQUIRE(r.trades[0].getSellerId() == id(2));
}

// ---------------------------------------------------------------------------
// Market orders
// ---------------------------------------------------------------------------
TEST_CASE("Market buy order matches against resting asks", "[market]") {
    Order_Book book;
    rest(book, 1, Side::Sell, 98, 10);

    auto r = book.addMarketOrder(id(2), Side::Buy, qty(4));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getPrice()    == px(98));
    REQUIRE(r.trades[0].getQuantity() == qty(4));
    REQUIRE(r.cancelled == qty(0));
    REQUIRE(book.size() == 1);  // 6 still resting
}

TEST_CASE("Market sell order matches against resting bids", "[market]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 105, 8);

    auto r = book.addMarketOrder(id(2), Side::Sell, qty(8));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getPrice()    == px(105));
    REQUIRE(r.trades[0].getQuantity() == qty(8));
    REQUIRE(book.empty());
}

TEST_CASE("Market order reports the quantity it could not fill", "[market]") {
    Order_Book book;
    rest(book, 1, Side::Sell, 100, 3);

    auto r = book.addMarketOrder(id(2), Side::Buy, qty(10));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.cancelled == qty(7));
    REQUIRE(book.empty());   // market orders never rest
}

TEST_CASE("Market order with no liquidity produces no trades", "[market]") {
    Order_Book book;
    auto r = book.addMarketOrder(id(1), Side::Buy, qty(5));
    REQUIRE(r.trades.empty());
    REQUIRE(r.cancelled == qty(5));
    REQUIRE(book.empty());
}

// ---------------------------------------------------------------------------
// Modify order
// ---------------------------------------------------------------------------
TEST_CASE("Modify reduces quantity in-place and preserves position", "[modify]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 10);
    rest(book, 2, Side::Buy, 100, 5);

    REQUIRE(book.modifyOrder(id(1), qty(6)) == ModifyResult::Ok);

    auto r = book.addLimitOrder(id(3), Side::Sell, px(100), qty(6));
    REQUIRE(r.trades.size() == 1);
    REQUIRE(r.trades[0].getBuyerId() == id(1));
    REQUIRE(r.trades[0].getQuantity() == qty(6));
}

TEST_CASE("Modify to the same quantity keeps queue position", "[modify]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);
    rest(book, 2, Side::Buy, 100, 5);

    REQUIRE(book.modifyOrder(id(1), qty(5)) == ModifyResult::Ok);

    auto r = book.addLimitOrder(id(3), Side::Sell, px(100), qty(5));
    REQUIRE(r.trades[0].getBuyerId() == id(1));   // was id(2) before the fix
}

TEST_CASE("Modify increasing quantity moves the order to the back", "[modify]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);
    rest(book, 2, Side::Buy, 100, 5);

    REQUIRE(book.modifyOrder(id(1), qty(8)) == ModifyResult::Ok);
    REQUIRE(book.size() == 2);

    auto r = book.addLimitOrder(id(3), Side::Sell, px(100), qty(5));
    REQUIRE(r.trades[0].getBuyerId() == id(2));
}

TEST_CASE("Modify to zero removes the order", "[modify]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 5);

    REQUIRE(book.modifyOrder(id(1), qty(0)) == ModifyResult::Ok);
    REQUIRE(book.empty());
    REQUIRE(book.cancelOrder(id(1)) == CancelResult::NotFound);
}

TEST_CASE("Modify non-existent order returns NotFound", "[modify]") {
    Order_Book book;
    REQUIRE(book.modifyOrder(id(99), qty(5)) == ModifyResult::NotFound);
}

// ---------------------------------------------------------------------------
// Market-data snapshots and invariants
// ---------------------------------------------------------------------------
TEST_CASE("Empty book has no best bid or ask", "[snapshot]") {
    Order_Book book;
    REQUIRE_FALSE(book.bestBid().has_value());
    REQUIRE_FALSE(book.bestAsk().has_value());
    const auto snapshot = book.snapshot();
    REQUIRE(snapshot.bids.empty());
    REQUIRE(snapshot.asks.empty());
    REQUIRE(book.validate());
}

TEST_CASE("Best bid, best ask and depth are aggregated by price", "[snapshot]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 99, 5);
    rest(book, 2, Side::Buy, 99, 7);
    rest(book, 3, Side::Buy, 98, 10);
    rest(book, 4, Side::Sell, 101, 4);
    rest(book, 5, Side::Sell, 101, 6);
    rest(book, 6, Side::Sell, 102, 8);
    REQUIRE(book.validate());

    REQUIRE(book.bestBid().has_value());
    REQUIRE(book.bestAsk().has_value());
    REQUIRE(*book.bestBid() == px(99));
    REQUIRE(*book.bestAsk() == px(101));

    const auto snapshot = book.snapshot(2);
    REQUIRE(snapshot.bids.size() == 2);
    REQUIRE(snapshot.bids[0].price == px(99));
    REQUIRE(snapshot.bids[0].quantity == qty(12));
    REQUIRE(snapshot.bids[0].order_count == 2);
    REQUIRE(snapshot.bids[1].price == px(98));
    REQUIRE(snapshot.bids[1].quantity == qty(10));

    REQUIRE(snapshot.asks.size() == 2);
    REQUIRE(snapshot.asks[0].price == px(101));
    REQUIRE(snapshot.asks[0].quantity == qty(10));
    REQUIRE(snapshot.asks[0].order_count == 2);
    REQUIRE(snapshot.asks[1].price == px(102));
    REQUIRE(snapshot.asks[1].quantity == qty(8));
}

TEST_CASE("Snapshot after partial fill and cancel stays consistent", "[snapshot]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 100, 10);
    rest(book, 2, Side::Sell, 101, 10);
    REQUIRE(book.validate());

    auto result = book.addMarketOrder(id(3), Side::Sell, qty(4));
    REQUIRE(result.trades.size() == 1);
    REQUIRE(book.validate());
    REQUIRE(book.bestBid().has_value());
    REQUIRE(*book.bestBid() == px(100));
    REQUIRE(book.depth(Side::Buy, 1)[0].quantity == qty(6));

    REQUIRE(book.cancelOrder(id(1)) == CancelResult::Ok);
    REQUIRE(book.validate());
    REQUIRE_FALSE(book.bestBid().has_value());
    REQUIRE(book.size() == 1);
}

TEST_CASE("Validate after modify and full sweep", "[snapshot]") {
    Order_Book book;
    rest(book, 1, Side::Buy, 99, 10);
    rest(book, 2, Side::Sell, 101, 4);
    REQUIRE(book.validate());

    auto result = book.addMarketOrder(id(3), Side::Buy, qty(4));
    REQUIRE(result.trades.size() == 1);
    REQUIRE(book.validate());
    REQUIRE(book.size() == 1);

    REQUIRE(book.modifyOrder(id(1), qty(12)) == ModifyResult::Ok);
    REQUIRE(book.validate());

    auto sweep = book.addMarketOrder(id(4), Side::Sell, qty(12));
    REQUIRE(sweep.trades.size() == 1);
    REQUIRE(book.empty());
    REQUIRE(book.validate());
}
