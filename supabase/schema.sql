-- Lucii (Know Your Rights) — Supabase schema, RLS, and concurrency-safe limits
-- Run this entire script in the Supabase SQL Editor.

create extension if not exists pgcrypto;

-- 1. Tables
create table if not exists public.chats (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null check (char_length(title) between 1 and 120),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_chats_user_updated
  on public.chats (user_id, updated_at desc);

create table if not exists public.messages (
  id uuid primary key default gen_random_uuid(),
  chat_id uuid not null references public.chats(id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  citations jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists idx_messages_chat_created
  on public.messages (chat_id, created_at asc);

-- 2. Row Level Security (users can only access their own chats and messages)
alter table public.chats enable row level security;
alter table public.messages enable row level security;

drop policy if exists "chats_select_own" on public.chats;
create policy "chats_select_own"
  on public.chats for select
  using (auth.uid() = user_id);

drop policy if exists "chats_insert_own" on public.chats;
create policy "chats_insert_own"
  on public.chats for insert
  with check (auth.uid() = user_id);

drop policy if exists "chats_update_own" on public.chats;
create policy "chats_update_own"
  on public.chats for update
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

drop policy if exists "chats_delete_own" on public.chats;
create policy "chats_delete_own"
  on public.chats for delete
  using (auth.uid() = user_id);

drop policy if exists "messages_select_own" on public.messages;
create policy "messages_select_own"
  on public.messages for select
  using (
    exists (
      select 1 from public.chats c
      where c.id = messages.chat_id
        and c.user_id = auth.uid()
    )
  );

drop policy if exists "messages_insert_own" on public.messages;
create policy "messages_insert_own"
  on public.messages for insert
  with check (
    exists (
      select 1 from public.chats c
      where c.id = messages.chat_id
        and c.user_id = auth.uid()
    )
  );

drop policy if exists "messages_delete_own" on public.messages;

-- 2b. Least-privilege table grants
-- (updated_at on chats is bumped by a SECURITY DEFINER trigger; chat deletion cascades to messages)
revoke all on table public.chats from public, anon, authenticated;
revoke all on table public.messages from public, anon, authenticated;

grant select, insert, delete on table public.chats to authenticated;
grant select, insert on table public.messages to authenticated;

-- 3. Concurrency-safe limits (advisory transaction locks prevent parallel bypass)

-- Max 10 chats per user
create or replace function public.enforce_chat_limit()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  chat_count integer;
begin
  perform pg_advisory_xact_lock(hashtext('lucii_chat_limit:' || new.user_id::text));
  select count(*) into chat_count
  from public.chats
  where user_id = new.user_id;

  if chat_count >= 10 then
    raise exception 'Delete a chat to start a new one'
      using errcode = 'P0001';
  end if;

  return new;
end;
$$;

drop trigger if exists trg_enforce_chat_limit on public.chats;
create trigger trg_enforce_chat_limit
  before insert on public.chats
  for each row execute function public.enforce_chat_limit();

-- Max 20 user questions per chat
create or replace function public.enforce_message_limit()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  q_count integer;
begin
  if new.role = 'user' then
    perform pg_advisory_xact_lock(hashtext('lucii_msg_limit:' || new.chat_id::text));
    select count(*) into q_count
    from public.messages
    where chat_id = new.chat_id
      and role = 'user';

    if q_count >= 20 then
      raise exception 'You reached the 20-question limit for this chat. Please start a new chat.'
        using errcode = 'P0001';
    end if;
  end if;

  return new;
end;
$$;

drop trigger if exists trg_enforce_message_limit on public.messages;
create trigger trg_enforce_message_limit
  before insert on public.messages
  for each row execute function public.enforce_message_limit();

-- Bump parent chat updated_at whenever a message is inserted
create or replace function public.touch_chat_updated_at()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  update public.chats
  set updated_at = now()
  where id = new.chat_id;
  return new;
end;
$$;

drop trigger if exists trg_touch_chat_updated_at on public.messages;
create trigger trg_touch_chat_updated_at
  after insert on public.messages
  for each row execute function public.touch_chat_updated_at();
