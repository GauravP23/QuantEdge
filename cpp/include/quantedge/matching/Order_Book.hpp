#pragma once

#include "Order.hpp"
#include "Trade.hpp"
#include "Result.hpp"
#include <algorithm>
#include <cassert>
#include <list>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

// What happened to a new order.
struct AddOrderResult {
    AddResult result = AddResult::Ok;
    Trades    trades;                 // fills, in the order they happened
    Quantity  resting{0};             // limit orders: quantity left resting in the book
    Quantity  cancelled{0};           // market orders: quantity that found no liquidity and was dropped
};

class Order_Book {
public:
    explicit Order_Book(std::size_t expected_capacity = 1024) {
        orderMap_.reserve(expected_capacity);
    }

    // Add a limit order. It first trades against the opposite side at the
    // resting orders' prices; any remainder rests in the book.
    [[nodiscard]] AddOrderResult addLimitOrder(Order_Id id, Side side, Price price, Quantity quantity) {
        AddOrderResult out;
        if (orderMap_.contains(id))        { out.result = AddResult::DuplicateId;  return out; }
        if (quantity == Quantity{0})       { out.result = AddResult::ZeroQuantity; return out; }
        if (!price.isValid())              { out.result = AddResult::InvalidPrice; return out; }

        auto order = std::make_unique<Order>(id, side, price, quantity);
        matchIncoming(*order, out.trades);

        if (!order->isFilled()) {
            out.resting = order->getRemainingQuantity();
            insertIntoBook(std::move(order));
        }
        return out;
    }

    // Add a market order. It trades at the best available prices and never
    // rests; whatever can't be filled is cancelled and reported.
    [[nodiscard]] AddOrderResult addMarketOrder(Order_Id id, Side side, Quantity quantity) {
        AddOrderResult out;
        if (orderMap_.contains(id))  { out.result = AddResult::DuplicateId;  return out; }
        if (quantity == Quantity{0}) { out.result = AddResult::ZeroQuantity; return out; }

        Order order(id, side, quantity);
        matchIncoming(order, out.trades);
        out.cancelled = order.getRemainingQuantity();
        return out;
    }

    [[nodiscard]] CancelResult cancelOrder(Order_Id order_id) noexcept {
        auto it = orderMap_.find(order_id);
        if (it == orderMap_.end())
            return CancelResult::NotFound;

        removeFromBook(it->second.get());
        orderMap_.erase(it);
        return CancelResult::Ok;
    }

    // Reducing quantity keeps the order's place in the queue. Increasing it
    // re-queues the order at the back of its price level (loses priority).
    // The same quantity is a no-op; zero cancels the order.
    [[nodiscard]] ModifyResult modifyOrder(Order_Id order_id, Quantity new_qty) {
        auto it = orderMap_.find(order_id);
        if (it == orderMap_.end())
            return ModifyResult::NotFound;

        OrderRawPtr order = it->second.get();
        const Quantity current = order->getRemainingQuantity();

        if (new_qty == current)
            return ModifyResult::Ok;

        if (new_qty < current) {
            order->Fill(Quantity{current.value() - new_qty.value()});
            if (order->isFilled()) {
                removeFromBook(order);
                orderMap_.erase(it);
            }
            return ModifyResult::Ok;
        }

        // Increase: move to the back of the same price level.
        const Side  side  = order->getSide();
        const Price price = order->getPrice();
        removeFromBook(order);
        orderMap_.erase(it);
        // A resting order never crosses the opposite side, so this can't trade.
        (void)addLimitOrder(order_id, side, price, new_qty);
        return ModifyResult::Ok;
    }

    [[nodiscard]] bool empty() const noexcept { return orderMap_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return orderMap_.size(); }

private:
    using Level = std::list<OrderRawPtr>;

    // bids: highest price first; asks: lowest price first
    std::map<Price, Level, std::greater<Price>>             bidList_;
    std::map<Price, Level, std::less<Price>>                askList_;
    std::unordered_map<Order_Id, Orderptr, Order_Id::Hash>  orderMap_;

    // Trades an incoming order against the opposite side until it is filled,
    // the opposite side is empty, or (for limit orders) prices no longer cross.
    // Trades always execute at the RESTING order's price.
    void matchIncoming(Order& incoming, Trades& trades) {
        if (incoming.getSide() == Side::Buy) sweep(askList_, incoming, trades);
        else                                 sweep(bidList_, incoming, trades);
    }

    // Template because bidList_ and askList_ have different comparator types.
    template <typename Levels>
    void sweep(Levels& opposite, Order& incoming, Trades& trades) {
        const bool isMarket = incoming.getType() == Order_Type::Market;
        const bool isBuy    = incoming.getSide() == Side::Buy;

        while (!opposite.empty() && !incoming.isFilled()) {
            auto levelIt = opposite.begin();
            const Price levelPrice = levelIt->first;

            if (!isMarket) {
                const bool crosses = isBuy ? levelPrice <= incoming.getPrice()
                                           : levelPrice >= incoming.getPrice();
                if (!crosses) break;
            }

            Level& level = levelIt->second;
            while (!level.empty() && !incoming.isFilled()) {
                OrderRawPtr resting = level.front();
                const Quantity qty = std::min(incoming.getRemainingQuantity(),
                                              resting->getRemainingQuantity());
                incoming.Fill(qty);
                resting->Fill(qty);

                const Order_Id buyer  = isBuy ? incoming.getOrderId() : resting->getOrderId();
                const Order_Id seller = isBuy ? resting->getOrderId() : incoming.getOrderId();
                trades.emplace_back(buyer, seller, levelPrice, qty);

                if (resting->isFilled()) {
                    level.pop_front();
                    orderMap_.erase(resting->getOrderId());   // frees the resting order
                }
            }

            if (level.empty())
                opposite.erase(levelIt);
        }
    }

    void insertIntoBook(Orderptr order) {
        OrderRawPtr raw = order.get();
        auto [it, inserted] = orderMap_.emplace(raw->getOrderId(), std::move(order));
        assert(inserted && "callers must reject duplicate IDs first");
        (void)it;

        Level& level = (raw->getSide() == Side::Buy) ? bidList_[raw->getPrice()]
                                                     : askList_[raw->getPrice()];
        level.push_back(raw);
        raw->location_ = std::prev(level.end());
    }

    void removeFromBook(OrderRawPtr order) noexcept {
        if (order->getSide() == Side::Buy) removeFrom(bidList_, order);
        else                               removeFrom(askList_, order);
    }

    template <typename Levels>
    static void removeFrom(Levels& levels, OrderRawPtr order) noexcept {
        auto levelIt = levels.find(order->getPrice());
        assert(levelIt != levels.end() && "every resting order has a price level");
        levelIt->second.erase(order->location_);
        if (levelIt->second.empty())
            levels.erase(levelIt);
    }
};
