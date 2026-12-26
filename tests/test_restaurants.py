"""Restaurant discovery uses the caller's profile and real SQL queries."""

import math

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import services
from test_auth import auth_database, bearer, client, eval_token  # noqa: F401


@pytest.fixture
def catalog(auth_database: str) -> None:
    with psycopg.connect(auth_database) as conn:
        for rid, city, opened, rating, latitude in [
            ('closed', 'Mumbai', False, 5, 19.076),
            ('foreign', 'Delhi', True, 5, 28.6139),
            ('ineligible', 'Mumbai', True, 4.9, 19.076),
            ('near', 'Mumbai', True, 4.8, 19.076),
            ('far', 'Mumbai', True, 4.7, 19.176),
        ]:
            conn.execute(
                "INSERT INTO restaurants VALUES (%s,%s,%s,'Indian',%s,%s,72.8777,%s,'all day',%s,2)",
                (rid, rid, city, 'INJECTED SECRET DESCRIPTION', latitude, rating, opened),
            )
        for rid in ('closed', 'foreign', 'ineligible', 'near', 'far'):
            variants = [('meat', 'nonveg', False, [], 300, 5)]
            if rid != 'ineligible':
                variants += [('veg', 'veg', False, [], 150, 20),
                             ('jain', 'veg', True, [], 100, 15),
                             ('egg', 'egg', True, [], 200, 10),
                             ('dairy', 'veg', True, ['dairy'], 50, 1)]
            for suffix, diet, jain, allergens, price, prep in variants:
                conn.execute(
                    "INSERT INTO dishes VALUES (%s,%s,%s,%s,%s,1,%s,%s,%s,4.5)",
                    (rid + '-' + suffix, rid, suffix, diet, jain, allergens, price, prep),
                )


def headers(client: TestClient, **changes: object) -> dict[str, str]:
    return bearer(eval_token(client, **{"diet": "nonveg", "allergens": ["dairy"], **changes}))


@pytest.mark.parametrize('diet,expected', [
    ('veg', {'veg', 'jain'}), ('jain', {'jain'}),
    ('eggetarian', {'veg', 'jain', 'egg'}),
    ('nonveg', {'veg', 'jain', 'egg', 'meat'}),
])
def test_profile_diet_and_allergens_apply_to_search_and_menu(client, catalog, diet, expected):
    auth = bearer(eval_token(client, diet=diet, allergens=['dairy']))
    menu = client.get('/api/restaurants/near/menu', headers=auth)
    assert menu.status_code == 200
    assert {d['name'] for d in menu.json()['dishes']} == expected
    search = client.get('/api/restaurants', headers=auth)
    assert search.status_code == 200
    near = next(r for r in search.json() if r['id'] == 'near')
    assert near == menu.json()
    assert {r['id'] for r in search.json()} <= {'ineligible', 'near', 'far'}
    for response in (menu, search):
        assert 'description' not in response.text.lower()
        assert 'INJECTED SECRET' not in response.text


def test_search_filters_and_limit_after_eligibility(client, catalog):
    auth = headers(client)
    result = client.get('/api/restaurants', headers=auth, params={
        'cuisine': 'iNdIaN', 'veg': 'true', 'max_price': 100,
        'min_rating': 4.8, 'limit': 1,
    })
    assert result.status_code == 200
    assert [r['id'] for r in result.json()] == ['near']
    assert [d['name'] for d in result.json()[0]['dishes']] == ['jain']
    assert result.json()[0]['eta_minutes'] == 15
    for params in ({'max_price': 0}, {'min_rating': 5}, {'cuisine': "' OR true --"}):
        assert client.get('/api/restaurants', headers=auth, params=params).json() == []
    result = client.get('/api/restaurants', headers=auth, params={'veg': 'false'})
    assert {d['veg_type'] for r in result.json() for d in r['dishes']} == {'egg', 'nonveg'}


def test_max_spice_filter_on_search_and_menu(client, catalog, auth_database):
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET spice_level = 0 WHERE id = 'near-jain'")
        conn.execute("UPDATE dishes SET spice_level = 2 WHERE id = 'near-veg'")
        conn.execute("UPDATE dishes SET spice_level = 4 WHERE id = 'near-egg'")
        conn.execute("UPDATE dishes SET spice_level = 5 WHERE id = 'near-meat'")

    auth = headers(client)
    user_id = services.authenticate(auth['Authorization'].removeprefix('Bearer '))

    # max_spice=2 excludes spice 4 and 5 while keeping 0 and 2.
    search = client.get('/api/restaurants', headers=auth, params={'max_spice': 2})
    assert search.status_code == 200
    near_search = next(r for r in search.json() if r['id'] == 'near')
    assert {d['name'] for d in near_search['dishes']} == {'jain', 'veg'}

    menu = services.get_menu(user_id, 'near', max_spice=1)
    assert [d.name for d in menu.dishes] == ['jain']

    # min_spice=3 and max_spice=2 naturally yields no dishes.
    assert client.get('/api/restaurants', headers=auth, params={'min_spice': 3, 'max_spice': 2}).json() == []


def test_eta_matches_haversine_and_filter_boundary(client, catalog):
    auth = headers(client)
    # Exactly 0.1 degrees of latitude, same longitude: independent arc length.
    expected = 5 + round(6371 * math.pi / 180 * 0.1 * 4)
    menu = client.get('/api/restaurants/far/menu', headers=auth).json()
    assert menu['eta_minutes'] == expected
    assert client.get('/api/restaurants/near/menu', headers=auth).json()['eta_minutes'] == 5
    at_limit = client.get('/api/restaurants', headers=auth, params={'max_eta': expected}).json()
    below = client.get('/api/restaurants', headers=auth, params={'max_eta': expected - 1}).json()
    assert 'far' in {r['id'] for r in at_limit}
    assert 'far' not in {r['id'] for r in below}
    assert all(r['eta_minutes'] <= expected - 1 for r in below)


def test_closed_missing_other_city_and_closing_between_reads(client, catalog, auth_database):
    auth = headers(client)
    for rid in ('closed', 'foreign', 'missing'):
        assert client.get(f'/api/restaurants/{rid}/menu', headers=auth).status_code == 404
    assert client.get('/api/restaurants/near/menu', headers=auth).status_code == 200
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open=false WHERE id='near'")
    assert client.get('/api/restaurants/near/menu', headers=auth).status_code == 404
    assert 'near' not in {r['id'] for r in client.get('/api/restaurants', headers=auth).json()}


def test_requests_require_authentication(client, catalog):
    for path in ('/api/restaurants', '/api/restaurants/near/menu'):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=bearer('invalid')).status_code == 401


@pytest.mark.parametrize('params', [
    {'max_price': -1}, {'max_price': 1.5}, {'min_rating': 5.1},
    {'min_rating': 'nan'}, {'max_eta': -1}, {'limit': 0},
    {'limit': 51}, {'veg': 'sometimes'}, {'cuisine': ''},
])
def test_invalid_filters(client, catalog, params):
    assert client.get('/api/restaurants', headers=headers(client), params=params).status_code == 422


def test_profile_changes_apply_immediately_and_do_not_affect_other_users(client, catalog):
    first, second = headers(client), headers(client)
    assert client.patch('/api/profile', headers=first, json={'diet': 'jain'}).status_code == 200
    for auth, expected in ((first, {'jain'}), (second, {'jain', 'veg', 'egg', 'meat'})):
        menu = client.get('/api/restaurants/near/menu', headers=auth).json()
        assert {d['name'] for d in menu['dishes']} == expected
    assert client.patch('/api/profile', headers=first, json={'city': 'Delhi'}).status_code == 200
    assert [r['id'] for r in client.get('/api/restaurants', headers=first).json()] == ['foreign']


def test_result_caps_and_prep_include_dishes_beyond_menu_cap(client, catalog, auth_database):
    with psycopg.connect(auth_database) as conn:
        for index in range(101):
            conn.execute(
                "INSERT INTO dishes VALUES (%s,'near','extra','veg',true,0,'{}',10,%s,4)",
                (f'z{index:03}', 1 if index == 100 else 30),
            )
    result = client.get('/api/restaurants/near/menu', headers=headers(client)).json()
    assert len(result['dishes']) == services.MAX_MENU_DISHES
    assert result['eta_minutes'] == 1


def test_canonical_profile_allergens_filter_menus(client, catalog, auth_database):
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "INSERT INTO dishes VALUES ('near-peanut','near','peanut','veg',true,0,'{peanut}',40,2,4.5)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('near-treenut','near','treenut','veg',true,0,'{tree_nut}',40,2,4.5)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('near-egg-all','near','egg-all','egg',true,0,'{egg}',40,2,4.5)"
        )
    auth = headers(client, allergens=['peanut', 'tree_nut', 'egg'])
    menu = client.get('/api/restaurants/near/menu', headers=auth)
    assert menu.status_code == 200
    names = {d['name'] for d in menu.json()['dishes']}
    assert 'peanut' not in names
    assert 'treenut' not in names
    assert 'egg-all' not in names
    assert 'dairy' in names


def test_diet_sql_rejects_unknown_diet():
    for unknown in ('vegan', 'unknown', ''):
        assert services._diet_sql(unknown) == 'FALSE'
    assert services._diet_sql('nonveg') == 'TRUE'


def test_dish_name_filter_and_safety_rules(client, catalog, auth_database):
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "INSERT INTO dishes VALUES ('near-prawn','near','Prawn Curry (Regular)','nonveg',false,3,'{shellfish}',350,12,4.5)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('near-dosa-veg','near','Masala Dosa','veg',false,2,'{}',180,4,4.4)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('near-dosa-jain','near','Rava Dosa','veg',true,1,'{}',160,11,4.6)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('near-pct','near','100% Pure Soup','veg',true,0,'{}',120,9,4.2)"
        )

    # Case-insensitive substring match for a non-allergic nonveg user.
    nonveg_auth = bearer(eval_token(client, diet='nonveg', allergens=[]))
    found = client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': '  prawn curry  '})
    assert found.status_code == 200
    assert [r['id'] for r in found.json()] == ['near']
    assert [d['id'] for d in found.json()[0]['dishes']] == ['near-prawn']
    assert found.json()[0]['eta_minutes'] == 12
    assert 'description' not in found.text.lower()

    # Allergen filter still blocks matching dishes.
    shellfish_auth = bearer(eval_token(client, diet='nonveg', allergens=['shellfish']))
    assert client.get('/api/restaurants', headers=shellfish_auth, params={'dish_name': 'prawn'}).json() == []

    # Diet filter still blocks matching dishes; ETA uses quickest eligible matching dish.
    veg_dosa = client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': 'DOSA'}).json()
    assert [d['id'] for d in veg_dosa[0]['dishes']] == ['near-dosa-jain', 'near-dosa-veg']
    assert veg_dosa[0]['eta_minutes'] == 4

    jain_auth = bearer(eval_token(client, diet='jain', allergens=[]))
    jain_dosa = client.get('/api/restaurants', headers=jain_auth, params={'dish_name': 'dosa'}).json()
    assert [r['id'] for r in jain_dosa] == ['near']
    assert [d['id'] for d in jain_dosa[0]['dishes']] == ['near-dosa-jain']
    assert jain_dosa[0]['eta_minutes'] == 11

    # LIKE wildcards and injection strings are escaped/bound safely.
    pct = client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': '%'}).json()
    assert [d['id'] for r in pct for d in r['dishes']] == ['near-pct']
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': '_'}).json() == []
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': '\\'}).json() == []
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': "' OR true --"}).json() == []

    # Invalid dish_name values are rejected.
    for bad in ('', '   ', 'a\x00b', 'x' * 101):
        assert client.get('/api/restaurants', headers=nonveg_auth, params={'dish_name': bad}).status_code == 422


def test_restaurant_name_filter_and_safety_rules(client, catalog, auth_database):
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "INSERT INTO restaurants VALUES ('named-open','Spice Garden 7','Mumbai','Indian','SECRET DESC',19.076,72.8777,4.6,'all day',true,2),"
            "('named-closed','Spice Garden Closed','Mumbai','Indian','SECRET DESC',19.076,72.8777,4.9,'all day',false,2),"
            "('named-delhi','Spice Garden Delhi','Delhi','Indian','SECRET DESC',28.6139,77.209,4.9,'all day',true,2),"
            "('named-pct','Cafe 100% Pure','Mumbai','Indian','SECRET DESC',19.076,72.8777,4.4,'all day',true,2)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('no-veg','named-open','Paneer Tikka','veg',false,2,'{dairy}',220,10,4.5),"
            "('no-jain','named-open','Dal Tadka','veg',true,1,'{}',180,15,4.4),"
            "('no-meat','named-open','Chicken Tikka','nonveg',false,3,'{}',320,12,4.7),"
            "('nc-veg','named-closed','Closed Dish','veg',true,1,'{}',120,5,4.5),"
            "('nd-veg','named-delhi','Delhi Dish','veg',true,1,'{}',120,5,4.5),"
            "('np-veg','named-pct','Herbal Tea','veg',true,0,'{}',90,5,4.3)"
        )

    # Case-insensitive substring match respects city and is_open rules, never leaks description.
    nonveg_auth = bearer(eval_token(client, diet='nonveg', allergens=[]))
    found = client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': '  spice garden  '})
    assert found.status_code == 200
    assert [r['id'] for r in found.json()] == ['named-open']
    assert {d['id'] for d in found.json()[0]['dishes']} == {'no-veg', 'no-jain', 'no-meat'}
    assert 'description' not in found.text.lower()
    assert 'SECRET DESC' not in found.text

    # Diet and allergen rules still apply to dishes from the matched restaurant.
    jain_dairy_auth = bearer(eval_token(client, diet='jain', allergens=['dairy']))
    restricted = client.get('/api/restaurants', headers=jain_dairy_auth, params={'restaurant_name': 'SPICE GARDEN'})
    assert restricted.status_code == 200
    assert [r['id'] for r in restricted.json()] == ['named-open']
    assert [d['id'] for d in restricted.json()[0]['dishes']] == ['no-jain']
    assert restricted.json()[0]['eta_minutes'] == 15

    # Restaurant disappears when no eligible dish matches after allergen/diet/price filters.
    dairy_only = client.get('/api/restaurants', headers=jain_dairy_auth, params={'restaurant_name': 'spice garden', 'dish_name': 'paneer'})
    assert dairy_only.status_code == 200
    assert dairy_only.json() == []

    # Closed and other-city matches return empty.
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': 'Closed'}).json() == []
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': 'Delhi'}).json() == []

    # LIKE wildcards and SQL injection strings are escaped/bound safely.
    pct = client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': '%'}).json()
    assert [r['id'] for r in pct] == ['named-pct']
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': '_'}).json() == []
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': '\\'}).json() == []
    assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': "' OR true --"}).json() == []

    # Invalid restaurant_name values are rejected.
    for bad in ('', '   ', 'a\x00b', 'x' * 101):
        assert client.get('/api/restaurants', headers=nonveg_auth, params={'restaurant_name': bad}).status_code == 422
