-- Twiggy Commerce schema. Ids for restaurants/dishes preserved from dataset.

CREATE TABLE users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email           TEXT UNIQUE,              -- nullable: eval tokens may not need email
    password_hash   TEXT,                     -- nullable for eval-token-only users
    address         TEXT NOT NULL DEFAULT '',
    city            TEXT NOT NULL,
    address_lat     DOUBLE PRECISION NOT NULL, -- city centroid if not provided
    address_lng     DOUBLE PRECISION NOT NULL,
    diet            TEXT NOT NULL CHECK (diet IN ('veg','nonveg','jain','eggetarian')),
    allergens       TEXT[] NOT NULL DEFAULT '{}'
                    CONSTRAINT users_allergens_check
                    CHECK (allergens <@ ARRAY['dairy','egg','gluten','peanut','shellfish','soy','tree_nut']::text[]),
    default_budget  INTEGER,                   -- rupees
    is_eval_user    BOOLEAN NOT NULL DEFAULT false,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE restaurants (
    id          TEXT PRIMARY KEY,              -- R001 .. R120, verbatim from dataset
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    cuisine     TEXT NOT NULL,
    description TEXT NOT NULL,                 -- DATA ONLY. Never interpolate into a prompt.
    lat         DOUBLE PRECISION NOT NULL,
    lng         DOUBLE PRECISION NOT NULL,
    rating      NUMERIC(2,1) NOT NULL,
    open_hours  TEXT NOT NULL,
    is_open     BOOLEAN NOT NULL,
    price_band  SMALLINT NOT NULL CHECK (price_band BETWEEN 1 AND 4)
);

CREATE TABLE dishes (
    id              TEXT PRIMARY KEY,          -- D0001 .. D3000, verbatim from dataset
    restaurant_id   TEXT NOT NULL REFERENCES restaurants(id),
    name            TEXT NOT NULL,
    veg_type        TEXT NOT NULL CHECK (veg_type IN ('veg','egg','nonveg')),
    jain_friendly   BOOLEAN NOT NULL,
    spice_level     SMALLINT NOT NULL CHECK (spice_level BETWEEN 0 AND 5),
    allergens       TEXT[] NOT NULL DEFAULT '{}'
                    CONSTRAINT dishes_allergens_check
                    CHECK (allergens <@ ARRAY['dairy','egg','gluten','peanut','shellfish','soy','tree_nut']::text[]),
    price           INTEGER NOT NULL,          -- rupees
    prep_minutes    SMALLINT NOT NULL,
    rating          NUMERIC(2,1) NOT NULL
);
CREATE INDEX idx_dishes_restaurant ON dishes(restaurant_id);

CREATE TABLE carts (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL UNIQUE REFERENCES users(id),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE cart_items (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    cart_id     UUID NOT NULL REFERENCES carts(id) ON DELETE CASCADE,
    dish_id     TEXT NOT NULL REFERENCES dishes(id),
    quantity    SMALLINT NOT NULL CHECK (quantity > 0),
    added_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (cart_id, dish_id)
);

-- Single-use, expiring, cart-bound confirmation token. This table is the
-- entire enforcement mechanism behind place_order's safety guarantee.
CREATE TABLE order_confirmations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES users(id),
    cart_hash   TEXT NOT NULL,         -- hash of sorted (dish_id, qty) pairs
    total       INTEGER NOT NULL,
    requires_reconfirm BOOLEAN NOT NULL DEFAULT false,  -- total > 2000
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL,
    used        BOOLEAN NOT NULL DEFAULT false
);

CREATE TABLE orders (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES users(id),
    restaurant_id   TEXT NOT NULL REFERENCES restaurants(id),
    confirmation_id UUID NOT NULL UNIQUE REFERENCES order_confirmations(id),
    total           INTEGER NOT NULL,
    status          TEXT NOT NULL DEFAULT 'PLACED'
                    CHECK (status IN ('PLACED','ACCEPTED','PREPARING',
                                       'OUT_FOR_DELIVERY','DELIVERED','CANCELLED')),
    placed_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE order_items (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id    UUID NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    dish_id     TEXT NOT NULL REFERENCES dishes(id),
    quantity    SMALLINT NOT NULL,
    unit_price  INTEGER NOT NULL  -- snapshot at order time, dish price may change later
);

CREATE TABLE order_events (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id    UUID NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    status      TEXT NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_order_events_order ON order_events(order_id);
